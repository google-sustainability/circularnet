# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tracking, progressive online classification, and batch statistics logic."""

from __future__ import annotations

import collections
from collections.abc import Sequence
import datetime
import math
import time
from typing import Any

import config_loader
import cv2
import dinov3_classifier
import numpy as np
from PIL import Image
import tqdm
import trackers


class TrackManager:
  """Manages trajectories, progressive crop classification, and batch stats."""

  # How often (in processed frames) to scan for finished tracks to prune/evict.
  _RELEASE_SCAN_EVERY = 10
  # Phase-correlation working width in pixels (~4x downscale of 1820 px).
  _BELT_WIDTH = 480
  # Minimum phase-correlation peak response; below this reuse the last shift.
  _MIN_RESPONSE = 0.1
  # Maximum number of finalized track IDs retained in the deduplication ring.
  _MAX_COUNTED_TRACK_HISTORY = 10000

  def __init__(
      self,
      tracking_config: config_loader.TrackingConfig,
      prompt_config: config_loader.PromptConfig,
      vis_config: config_loader.VisualizationConfig,
      collapsed_categories: (
          config_loader.CollapsedCategoriesConfig | None
      ) = None,
      classifier: Any | None = None,
  ) -> None:
    """Initializes the track manager, crop extractor, and batch accumulator.

    Args:
      tracking_config: Multi-object tracking and crop sampling settings.
      prompt_config: Crop geometry and padding settings.
      vis_config: Visualization settings (used for neutral background color and
        artifact retention flags).
      collapsed_categories: Optional category mapping for resolving `accepted`
        (`grade1`) vs `rejected` (`grade3`) verdicts.
      classifier: Optional `DINOv3Classifier` for progressive online
        classification during `update_and_extract_crops`.

    Raises:
      ValueError: If `tracking_config.crop_extraction` is not one of
        `'full_frame'`, `'roi'`, or `'lazy'`.
    """
    self._tracking_enabled = tracking_config.enable
    self._tracker = trackers.ByteTrackTracker(
        minimum_iou_threshold=tracking_config.bytetrack_minimum_iou_threshold,
        minimum_consecutive_frames=(
            tracking_config.bytetrack_minimum_consecutive_frames
        ),
    )
    self._crop_size = prompt_config.crop_size
    self._buffer = prompt_config.crop_buffer_pixels
    self._bg_color = vis_config.background_blend_color_rgb
    self._retain_crop_images = bool(
        vis_config.save_track_grids or vis_config.save_classified_crops
    )
    self._retain_ballot_history = bool(
        self._retain_crop_images or vis_config.save_per_crop_predictions
    )
    self._collapsed_categories = (
        collapsed_categories
        if collapsed_categories is not None
        else config_loader.CollapsedCategoriesConfig(enable=False)
    )
    self._classifier = classifier

    self._extraction_stride = max(1, int(tracking_config.extraction_stride))
    self._max_classified = max(0, int(tracking_config.max_classified_per_track))
    self._belt_comp = bool(tracking_config.belt_motion_compensation)
    self._crop_mode = tracking_config.crop_extraction
    if self._crop_mode not in ("full_frame", "roi", "lazy"):
      raise ValueError(
          "crop_extraction must be full_frame|roi|lazy, got"
          f" {self._crop_mode!r}"
      )
    self._release = bool(tracking_config.release_finished_tracks)
    self._online_classification = bool(tracking_config.online_classification)
    self._edge_margin = max(0, int(tracking_config.edge_margin_pixels))
    self._online_interval = max(
        1, int(tracking_config.online_sample_interval_frames)
    )

    self._crop_records: dict[int, list[dict[str, Any]]] = {}
    self._online_ballots: dict[int, list[dict[str, Any]]] = {}
    self._archived_ballots: dict[int, list[dict[str, Any]]] = {}
    self._track_verdicts: dict[int, dict[str, Any]] = {}
    self._interior_classified_count: dict[int, int] = {}
    self._last_classified_frame: dict[int, int] = {}
    self._next_standalone_id = 1
    self._frames_seen: dict[int, int] = {}
    self._frame_no = 0
    self._last_seen: dict[int, int] = {}
    self._finalized: set[int] = set()
    self._late_records = 0

    self._prev_small: np.ndarray | None = None
    self._belt_window: np.ndarray | None = None
    self._last_shift: tuple[float, float] | None = None
    self._belt_offset = np.zeros(2, dtype=np.float64)

    # Hardware-bracketed batch state
    self._batch_active = True
    self._batch_id = "default"
    self._batch_start_time = time.time()
    self._batch_end_time: float | None = None
    self._batch_class_counts: collections.Counter[str] = collections.Counter()
    self._batch_category_counts: collections.Counter[str] = (
        collections.Counter()
    )
    self._counted_track_ids: collections.deque[int] = collections.deque(
        maxlen=self._MAX_COUNTED_TRACK_HISTORY
    )
    self._counted_track_set: set[int] = set()
    self._reset_belt_state()

  def reset(self) -> None:
    """Resets tracker ID counter and clears all collected crop records."""
    self._tracker.reset()
    self._crop_records.clear()
    self._online_ballots.clear()
    self._archived_ballots.clear()
    self._track_verdicts.clear()
    self._interior_classified_count.clear()
    self._last_classified_frame.clear()
    self._frames_seen.clear()
    self._last_seen.clear()
    self._finalized.clear()
    self._frame_no = 0
    self._late_records = 0
    self._reset_belt_state()
    self._next_standalone_id = 1
    self._counted_track_ids.clear()
    self._counted_track_set.clear()
    self.start_batch("default")

  # --- Hardware-bracketed batch control ------------------------------------

  def start_batch(self, batch_id: str | None = None) -> str:
    """Starts a new hardware-bracketed statistical sampling batch.

    Resets batch counters while preserving active tracker trajectories on the
    conveyor belt so camera streaming continues uninterrupted.

    Args:
      batch_id: Optional identifier for the batch. Defaults to a UTC timestamp
        string.

    Returns:
      The active `batch_id`.
    """
    if self._release:
      self._release_finished_tracks()
    elif not self._batch_active:
      horizon = self._tracker.max_time_lost + 2
      for tracker_id in list(self._track_verdicts):
        last_frame = self._last_seen.get(tracker_id)
        if last_frame is None or (self._frame_no - last_frame) > horizon:
          self._mark_track_counted(tracker_id)

    if batch_id is None:
      now_str = datetime.datetime.now(datetime.timezone.utc).strftime(
          "%Y%m%d_%H%M%S"
      )
      batch_id = f"batch_{now_str}"
    self._batch_active = True
    self._batch_id = batch_id
    self._batch_start_time = time.time()
    self._batch_end_time = None
    self._batch_class_counts.clear()
    self._batch_category_counts.clear()
    self._archived_ballots.clear()
    return self._batch_id

  def stop_batch(self, flush_active_tracks: bool = True) -> dict[str, Any]:
    """Stops the current batch, optionally committing in-flight belt tracks.

    Args:
      flush_active_tracks: When True, any currently tracked bottles on the belt
        that already have a classification verdict are committed to the closing
        batch and marked as counted so they are not double-counted in the next
        batch.

    Returns:
      The finalized batch summary dictionary.
    """
    if flush_active_tracks and self._batch_active:
      for tracker_id in list(self._last_seen):
        self._commit_track_to_batch(tracker_id)
    self._batch_end_time = time.time()
    summary = self.get_batch_summary(include_active_tracks=False)
    self._batch_active = False
    summary["is_active"] = False
    return summary

  def get_batch_summary(
      self, include_active_tracks: bool = True
  ) -> dict[str, Any]:
    """Returns a summary of `grade1` (accept) vs `grade3` (reject) counts.

    Args:
      include_active_tracks: When True, includes provisional/current verdicts of
        active tracks still on the belt that have not yet been committed to the
        finalized batch counters.

    Returns:
      Dictionary containing `batch_id`, `is_active`, `total_objects`,
      `accepted_count`, `rejected_count`, `accept_pct`, `reject_pct`,
      `by_category`, `by_class`, and `duration_seconds`.
    """
    class_counts = collections.Counter(self._batch_class_counts)
    category_counts = collections.Counter(self._batch_category_counts)

    if include_active_tracks and self._batch_active:
      for tracker_id in self._last_seen:
        if tracker_id in self._counted_track_set:
          continue
        verdict = self._track_verdicts.get(tracker_id)
        if verdict is None:
          continue
        final_class = verdict["final_class"]
        category = verdict["category"]
        class_counts[final_class] += 1
        category_counts[category] += 1

    total = sum(class_counts.values())
    accepted = category_counts.get("accepted", 0)
    rejected = category_counts.get("rejected", 0)
    end_ts = self._batch_end_time or time.time()
    duration_sec = max(0.0, end_ts - self._batch_start_time)

    return {
        "batch_id": self._batch_id,
        "is_active": self._batch_active,
        "total_objects": total,
        "accepted_count": accepted,
        "rejected_count": rejected,
        "accept_pct": (100.0 * accepted / total) if total > 0 else 0.0,
        "reject_pct": (100.0 * rejected / total) if total > 0 else 0.0,
        "by_category": dict(category_counts.most_common()),
        "by_class": dict(class_counts.most_common()),
        "duration_seconds": duration_sec,
    }

  def get_track_verdict(self, tracker_id: int) -> dict[str, Any] | None:
    """Returns the latest classification verdict for `tracker_id`, or None."""
    return self._track_verdicts.get(int(tracker_id))

  @property
  def track_verdicts(self) -> dict[int, dict[str, Any]]:
    """Shallow copy of active track verdicts."""
    return dict(self._track_verdicts)

  def _mark_track_counted(self, tracker_id: int) -> None:
    """Records `tracker_id` in the bounded deduplication ring."""
    if tracker_id in self._counted_track_set:
      return
    if (
        len(self._counted_track_ids) == self._MAX_COUNTED_TRACK_HISTORY
        and self._counted_track_ids
    ):
      evicted = self._counted_track_ids.popleft()
      self._counted_track_set.discard(evicted)
    self._counted_track_ids.append(tracker_id)
    self._counted_track_set.add(tracker_id)

  def _commit_track_to_batch(self, tracker_id: int) -> None:
    """Commits `tracker_id`'s verdict to the active batch if not yet counted."""
    if not self._batch_active or tracker_id in self._counted_track_set:
      return
    verdict = self._track_verdicts.get(tracker_id)
    if verdict is None:
      return
    self._batch_class_counts[verdict["final_class"]] += 1
    self._batch_category_counts[verdict["category"]] += 1
    self._mark_track_counted(tracker_id)

  # --- Belt motion compensation --------------------------------------------

  def _reset_belt_state(self) -> None:
    """Clears phase-correlation belt displacement state."""
    self._prev_small = None
    self._belt_window = None
    self._last_shift = None
    self._belt_offset = np.zeros(2, dtype=np.float64)

  def _update_belt_offset(
      self, image: Image.Image, rgb_array: np.ndarray | None = None
  ) -> np.ndarray:
    """Accumulates belt displacement between consecutive processed frames."""
    arr = rgb_array if rgb_array is not None else np.asarray(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    small_height = max(1, round(height * self._BELT_WIDTH / width))
    small = cv2.resize(
        gray, (self._BELT_WIDTH, small_height), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    if self._prev_small is not None and self._prev_small.shape == small.shape:
      if self._belt_window is None:
        self._belt_window = cv2.createHanningWindow(
            (self._BELT_WIDTH, small_height), cv2.CV_32F
        )
      (shift_x, shift_y), response = cv2.phaseCorrelate(
          self._prev_small, small, self._belt_window
      )
      if response < self._MIN_RESPONSE and self._last_shift is not None:
        shift_x, shift_y = self._last_shift
      else:
        self._last_shift = (shift_x, shift_y)
      scale = width / self._BELT_WIDTH
      self._belt_offset += (
          np.array([shift_x, shift_y], dtype=np.float64) * scale
      )
    self._prev_small = small
    return self._belt_offset

  # --- Per-frame update & progressive crop sampling ------------------------

  def _is_box_interior(
      self, box: Sequence[float], width: int, height: int
  ) -> bool:
    """Returns True if `box` is at least `_edge_margin` px inside the frame."""
    if self._edge_margin <= 0:
      return True
    x_min, y_min, x_max, y_max = box
    return (
        x_min >= self._edge_margin
        and y_min >= self._edge_margin
        and x_max <= (width - self._edge_margin)
        and y_max <= (height - self._edge_margin)
    )

  def _should_sample_online(
      self, tracker_id: int, seen_count: int, is_interior: bool
  ) -> tuple[bool, bool]:
    """Determines whether to classify the current sighting in online mode.

    Args:
      tracker_id: Active track ID.
      seen_count: Zero-based index of how many processed frames this track has
        appeared in so far.
      is_interior: Whether the bounding box is unclipped (away from frame
        borders).

    Returns:
      A tuple `(should_classify, is_provisional_crop)`.
    """
    interior_done = self._interior_classified_count.get(tracker_id, 0)
    max_crops = self._max_classified

    # On the very first confirmed sighting, always classify one crop so the live
    # UI immediately receives a verdict. If the bottle is still touching the
    # entry border, mark the ballot as provisional so subsequent unclipped
    # interior sightings supersede it.
    if seen_count == 0 and tracker_id not in self._online_ballots:
      return True, not is_interior

    if not is_interior:
      return False, False

    if max_crops > 0 and interior_done >= max_crops:
      return False, False

    # If the track only had a provisional border-clipped crop so far, classify
    # its first unclipped interior sighting immediately without waiting for
    # _online_interval.
    if interior_done == 0:
      return True, False

    last_frame = self._last_classified_frame.get(tracker_id, -self._frame_no)
    if (self._frame_no - last_frame) >= self._online_interval:
      return True, False

    return False, False

  def _update_track_verdict_from_ballots(self, tracker_id: int) -> None:
    """Recomputes and stores the resolved verdict for `tracker_id`."""
    ballots = self._online_ballots.get(tracker_id)
    if not ballots:
      return
    final_class, votes = self.resolve_track_label(ballots)
    category = self._collapsed_categories.resolve_grade_category(final_class)
    matching_confs = [
        float(b["predicted_probability"])
        for b in ballots
        if b["predicted_class"] == final_class
    ]
    mean_conf = (
        sum(matching_confs) / len(matching_confs) if matching_confs else 0.0
    )
    is_provisional = all(b.get("is_provisional", False) for b in ballots)
    self._track_verdicts[tracker_id] = {
        "final_class": final_class,
        "category": category,
        "vote_count": votes,
        "num_crops_classified": len(ballots),
        "confidence": mean_conf,
        "is_provisional": is_provisional,
    }

  def _run_online_classification_batch(
      self,
      pending_items: Sequence[tuple[int, str, Image.Image, bool]],
      classifier: dinov3_classifier.DINOv3Classifier,
  ) -> None:
    """Runs a single batched forward pass for all crops sampled this frame."""
    if not pending_items:
      return
    crops = [item[2] for item in pending_items]
    predictions = classifier.predict_batch(crops)
    for (tracker_id, frame_name, crop_img, is_provisional), pred in zip(
        pending_items, predictions
    ):
      ballot: dict[str, Any] = {
          "frame_name": frame_name,
          "is_provisional": is_provisional,
          **pred,
      }
      if self._retain_crop_images:
        ballot["crop"] = crop_img

      existing = self._online_ballots.setdefault(tracker_id, [])
      if not is_provisional:
        # Unclipped interior crop arrived: drop any provisional border-clipped
        # ballot so clipped entry frames never pollute the majority vote.
        existing[:] = [
            b for b in existing if not b.get("is_provisional", False)
        ]
        self._interior_classified_count[tracker_id] = (
            self._interior_classified_count.get(tracker_id, 0) + 1
        )
        self._last_classified_frame[tracker_id] = self._frame_no
      existing.append(ballot)
      self._update_track_verdict_from_ballots(tracker_id)

  def update_and_extract_crops(
      self,
      detections: Any,
      state: dict[str, Any],
      image: Image.Image,
      frame_name: str,
      classifier: dinov3_classifier.DINOv3Classifier | None = None,
      rgb_array: np.ndarray | None = None,
  ) -> tuple[Any, list[float]]:
    """Updates tracks, extracts crops, and optionally classifies online.

    Args:
      detections: `supervision.Detections` for the current frame.
      state: Detector state dictionary containing masks and boxes.
      image: Resized RGB PIL image for the current frame.
      frame_name: Basename of the source frame file.
      classifier: Optional `DINOv3Classifier` overriding `self._classifier` for
        progressive online classification.
      rgb_array: Optional pre-converted RGB `np.ndarray` matching `image` to
        avoid an extra array copy.

    Returns:
      A tuple `(updated_detections, unassigned_scores)`.
    """
    active_classifier = classifier or self._classifier
    if self._tracking_enabled:
      return self._update_with_tracking(
          detections, state, image, frame_name, active_classifier, rgb_array
      )
    return self._update_without_tracking(
        detections, state, image, frame_name, active_classifier, rgb_array
    )

  def _update_with_tracking(
      self,
      detections: Any,
      state: dict[str, Any],
      image: Image.Image,
      frame_name: str,
      classifier: dinov3_classifier.DINOv3Classifier | None,
      rgb_array: np.ndarray | None,
  ) -> tuple[Any, list[float]]:
    """Runs ByteTrack, extracts crops, and runs online classification."""
    self._frame_no += 1
    if self._release and self._frame_no % self._RELEASE_SCAN_EVERY == 0:
      self._release_finished_tracks()

    # Reset belt offset when no active tracks remain on the belt so cumulative
    # float32 coordinates inside ByteTrack's Kalman filter never drift over
    # multi-day continuous operation.
    if self._belt_comp and len(detections) == 0 and not self._last_seen:
      self._belt_offset = np.zeros(2, dtype=np.float64)

    pre_update_scores = (
        detections.confidence.copy() if len(detections) > 0 else None
    )
    if len(detections) > 0 and hasattr(detections, "data"):
      detections.data["state_idx"] = np.arange(len(detections), dtype=int)

    if self._belt_comp:
      offset = self._update_belt_offset(image, rgb_array)
      if len(detections) > 0:
        detections.data["orig_xyxy"] = detections.xyxy.copy()
        detections.xyxy = detections.xyxy.astype(np.float64) - np.concatenate(
            [offset, offset]
        )
    detections = self._tracker.update(detections)
    if (
        self._belt_comp
        and len(detections) > 0
        and hasattr(detections, "data")
        and "orig_xyxy" in detections.data
    ):
      detections.xyxy = detections.data["orig_xyxy"]

    unassigned_scores: list[float] = []
    if pre_update_scores is not None and detections.tracker_id is not None:
      unassigned_scores = [
          float(score)
          for score, tracker_id in zip(pre_update_scores, detections.tracker_id)
          if int(tracker_id) == -1
      ]

    if len(detections) == 0 or detections.tracker_id is None:
      return detections, unassigned_scores

    state_boxes = state["boxes"].numpy().astype(np.float32)
    det_boxes = detections.xyxy.astype(np.float32)
    frame = (
        (rgb_array if rgb_array is not None else np.asarray(image))
        if self._crop_mode != "full_frame"
        else None
    )
    width, height = image.size
    use_online = self._online_classification and classifier is not None
    pending_online: list[tuple[int, str, Image.Image, bool]] = []
    has_state_idx = (
        hasattr(detections, "data")
        and isinstance(detections.data, dict)
        and "state_idx" in detections.data
    )

    for row_idx in range(len(detections)):
      tracker_id = int(detections.tracker_id[row_idx])
      if tracker_id == -1:
        continue

      seen = self._frames_seen.get(tracker_id, 0)
      self._frames_seen[tracker_id] = seen + 1
      self._last_seen[tracker_id] = self._frame_no
      if seen % self._extraction_stride:
        continue

      if has_state_idx:
        state_row_idx = int(detections.data["state_idx"][row_idx])
      else:
        matching_rows = np.where(
            np.all(
                np.isclose(state_boxes, det_boxes[row_idx], atol=1e-3), axis=1
            )
        )[0]
        if matching_rows.size == 0:
          continue
        state_row_idx = int(matching_rows[0])

      if use_online:
        box_coords = det_boxes[row_idx].tolist()
        is_interior = self._is_box_interior(box_coords, width, height)
        should_classify, is_provisional = self._should_sample_online(
            tracker_id, seen, is_interior
        )
        if should_classify:
          crop_img = self._extract_eager_crop(
              image, frame, state, state_row_idx
          )
          pending_online.append(
              (tracker_id, frame_name, crop_img, is_provisional)
          )
        continue

      if tracker_id in self._finalized:
        self._late_records += 1
      self._crop_records.setdefault(tracker_id, []).append(
          self._make_record(image, frame, state, state_row_idx, frame_name)
      )

    if use_online and pending_online and classifier is not None:
      self._run_online_classification_batch(pending_online, classifier)

    return detections, unassigned_scores

  def _update_without_tracking(
      self,
      detections: Any,
      state: dict[str, Any],
      image: Image.Image,
      frame_name: str,
      classifier: dinov3_classifier.DINOv3Classifier | None,
      rgb_array: np.ndarray | None,
  ) -> tuple[Any, list[float]]:
    """Assigns a fresh sequential ID to every detection and extracts its crop."""
    if self._release:
      for prev_id, ballots in list(self._online_ballots.items()):
        self._archive_track_ballots(prev_id, ballots)
      self._online_ballots.clear()
      self._track_verdicts.clear()

    if len(detections) == 0:
      return detections, []

    num_detections = len(detections)
    assigned_ids = np.arange(
        self._next_standalone_id,
        self._next_standalone_id + num_detections,
        dtype=int,
    )
    detections.tracker_id = assigned_ids
    self._next_standalone_id += num_detections

    frame = (
        (rgb_array if rgb_array is not None else np.asarray(image))
        if self._crop_mode != "full_frame"
        else None
    )
    use_online = self._online_classification and classifier is not None
    pending_online: list[tuple[int, str, Image.Image, bool]] = []

    for row_idx in range(num_detections):
      tracker_id = int(assigned_ids[row_idx])
      if use_online:
        crop_img = self._extract_eager_crop(image, frame, state, row_idx)
        pending_online.append((tracker_id, frame_name, crop_img, False))
      else:
        self._crop_records.setdefault(tracker_id, []).append(
            self._make_record(image, frame, state, row_idx, frame_name)
        )

    if use_online and pending_online and classifier is not None:
      self._run_online_classification_batch(pending_online, classifier)
      for row_idx in range(num_detections):
        self._commit_track_to_batch(int(assigned_ids[row_idx]))

    return detections, []

  def _archive_track_ballots(
      self, tracker_id: int, ballots: list[dict[str, Any]]
  ) -> None:
    """Stores finalized `ballots` in `_archived_ballots` with bounded memory."""
    if not self._retain_ballot_history:
      for ballot in ballots:
        ballot.pop("crop", None)
        ballot.pop("all_probabilities", None)
      if (
          len(self._archived_ballots) >= self._MAX_COUNTED_TRACK_HISTORY
          and self._archived_ballots
      ):
        oldest_id = next(iter(self._archived_ballots))
        self._archived_ballots.pop(oldest_id, None)
    self._archived_ballots[tracker_id] = ballots

  def _release_finished_tracks(self) -> None:
    """Commits and evicts expired tracks (online) or prunes crops (offline)."""
    horizon = self._tracker.max_time_lost + 2

    # 1. Online-classified tracks: commit final verdict to batch stats and evict
    # per-track state so RAM stays bounded by currently visible bottles.
    expired_online_ids = [
        tracker_id
        for tracker_id, last_frame in self._last_seen.items()
        if (self._frame_no - last_frame) > horizon
        and tracker_id in self._online_ballots
    ]
    for tracker_id in expired_online_ids:
      self._commit_track_to_batch(tracker_id)
      self._finalized.add(tracker_id)
      ballots = self._online_ballots.pop(tracker_id, None)
      if ballots is not None:
        self._archive_track_ballots(tracker_id, ballots)
      self._track_verdicts.pop(tracker_id, None)
      self._frames_seen.pop(tracker_id, None)
      self._last_seen.pop(tracker_id, None)
      self._interior_classified_count.pop(tracker_id, None)
      self._last_classified_frame.pop(tracker_id, None)

    # 2. Offline crop records (when online_classification is disabled): prune
    # each expired track down to the crops classified at folder end.
    for tracker_id, records in list(self._crop_records.items()):
      last_frame = self._last_seen.get(tracker_id, self._frame_no)
      if (
          tracker_id in self._finalized
          or self._frame_no - last_frame <= horizon
      ):
        continue
      kept = self._select_for_classification(records)
      if self._crop_mode == "lazy":
        for record in kept:
          if "crop" not in record:
            record["crop"] = self._finish_crop(
                record.pop("roi_img"), record.pop("roi_mask")
            )
      self._crop_records[tracker_id] = kept
      self._finalized.add(tracker_id)

  @property
  def late_records(self) -> int:
    """Count of crop records that arrived for a track after it was pruned."""
    return self._late_records

  def _select_for_classification(
      self, records: list[dict[str, Any]]
  ) -> list[dict[str, Any]]:
    """Selects up to `max_classified_per_track` crops from the middle half."""
    max_crops = self._max_classified
    num_records = len(records)
    if not max_crops or max_crops >= num_records:
      return records
    low_idx = num_records // 4
    high_idx = (3 * num_records) // 4
    if high_idx - low_idx < max_crops:
      low_idx, high_idx = 0, num_records
    if max_crops == 1:
      return [records[(low_idx + high_idx) // 2]]
    span = high_idx - low_idx - 1
    return [
        records[low_idx + round(idx * span / (max_crops - 1))]
        for idx in range(max_crops)
    ]

  def classify_all_tracks(
      self, classifier: dinov3_classifier.DINOv3Classifier, batch_size: int
  ) -> dict[int, list[dict[str, Any]]]:
    """Returns all track predictions, classifying any remaining offline tracks."""
    track_predictions: dict[int, list[dict[str, Any]]] = {}

    # Include any tracks already classified progressively online.
    for tracker_id, ballots in self._archived_ballots.items():
      track_predictions[tracker_id] = list(ballots)
    for tracker_id, ballots in self._online_ballots.items():
      self._commit_track_to_batch(tracker_id)
      track_predictions[tracker_id] = list(ballots)

    if not self._crop_records:
      return track_predictions

    selected = {
        tracker_id: self._select_for_classification(records)
        for tracker_id, records in self._crop_records.items()
    }
    if self._crop_mode == "lazy":
      for records in selected.values():
        for record in records:
          if "crop" not in record:
            record["crop"] = self._finish_crop(
                record.pop("roi_img"), record.pop("roi_mask")
            )
      for records in self._crop_records.values():
        for record in records:
          record.pop("roi_img", None)
          record.pop("roi_mask", None)
    total_crops = sum(len(records) for records in selected.values())

    progress_bar = tqdm.tqdm(
        total=total_crops, desc="Classifying crops", unit="crop"
    )

    for tracker_id, records in selected.items():
      progress_bar.set_postfix_str(f"track {tracker_id:04d}")
      per_crop_preds = []

      chunks = [
          records[idx : idx + batch_size]
          for idx in range(0, len(records), batch_size)
      ]
      for chunk in chunks:
        pil_images = [record["crop"] for record in chunk]
        chunk_preds = classifier.predict_batch(pil_images)

        for record, pred in zip(chunk, chunk_preds):
          per_crop_preds.append({
              "frame_name": record["frame_name"],
              "crop": record["crop"],
              **pred,
          })
        progress_bar.update(len(chunk))

      track_predictions[tracker_id] = per_crop_preds
      self._online_ballots[tracker_id] = per_crop_preds
      self._update_track_verdict_from_ballots(tracker_id)
      self._commit_track_to_batch(tracker_id)

    progress_bar.close()
    return track_predictions

  def resolve_track_label(
      self, per_crop_predictions: Sequence[dict[str, Any]]
  ) -> tuple[str, int]:
    """Resolves a track's final class by majority vote and confidence sum."""
    vote_counter: collections.Counter[str] = collections.Counter()
    confidence_sums: dict[str, float] = collections.defaultdict(float)

    for pred in per_crop_predictions:
      cls_name = pred["predicted_class"]
      vote_counter[cls_name] += 1
      confidence_sums[cls_name] += pred["predicted_probability"]

    highest_votes = max(vote_counter.values())
    top_classes = [
        cls_name
        for cls_name, votes in vote_counter.items()
        if votes == highest_votes
    ]

    if len(top_classes) == 1:
      return top_classes[0], highest_votes

    highest_conf = max(confidence_sums[cls_name] for cls_name in top_classes)
    tied_conf_classes = sorted([
        cls_name
        for cls_name in top_classes
        if math.isclose(confidence_sums[cls_name], highest_conf)
    ])

    return tied_conf_classes[0], highest_votes

  def _roi_bounds(
      self, box: Sequence[float], height: int, width: int
  ) -> tuple[int, int, int, int]:
    """Computes padded bounding-box coordinates clipped to frame dimensions."""
    raw_x0, raw_y0, raw_x1, raw_y1 = [round(val) for val in box]
    if raw_x1 <= raw_x0 or raw_y1 <= raw_y0:
      return 0, 0, 0, 0
    x_min = min(width, max(0, raw_x0 - self._buffer))
    y_min = min(height, max(0, raw_y0 - self._buffer))
    x_max = max(x_min, min(width, raw_x1 + self._buffer))
    y_max = max(y_min, min(height, raw_y1 + self._buffer))
    return x_min, y_min, x_max, y_max

  def _extract_eager_crop(
      self,
      image: Image.Image,
      frame: np.ndarray | None,
      state: dict[str, Any],
      idx: int,
  ) -> Image.Image:
    """Extracts and finishes a single blended PIL crop immediately."""
    if self._crop_mode == "full_frame":
      return self._extract_blended_crop(image, state, idx)
    arr = frame if frame is not None else np.asarray(image)
    mask = np.squeeze(state["masks"][idx].numpy())
    x0, y0, x1, y1 = self._roi_bounds(state["boxes"][idx].tolist(), *mask.shape)
    return self._finish_crop(arr[y0:y1, x0:x1], mask[y0:y1, x0:x1])

  def _make_record(
      self,
      image: Image.Image,
      frame: np.ndarray | None,
      state: dict[str, Any],
      idx: int,
      frame_name: str,
  ) -> dict[str, Any]:
    """Builds a single crop record according to `self._crop_mode`."""
    if self._crop_mode == "full_frame":
      return {
          "frame_name": frame_name,
          "crop": self._extract_blended_crop(image, state, idx),
      }
    assert frame is not None
    mask = np.squeeze(state["masks"][idx].numpy())
    x0, y0, x1, y1 = self._roi_bounds(state["boxes"][idx].tolist(), *mask.shape)
    if self._crop_mode == "roi":
      return {
          "frame_name": frame_name,
          "crop": self._finish_crop(frame[y0:y1, x0:x1], mask[y0:y1, x0:x1]),
      }
    return {
        "frame_name": frame_name,
        "roi_img": frame[y0:y1, x0:x1].copy(),
        "roi_mask": mask[y0:y1, x0:x1].copy(),
    }

  def _blank_crop_canvas(self) -> np.ndarray:
    """Creates a blank `(crop_h, crop_w, 3)` canvas filled with `_bg_color`."""
    return np.full(
        (self._crop_size[0], self._crop_size[1], 3),
        self._bg_color,
        dtype=np.uint8,
    )

  def _composite_roi_onto_canvas(
      self, roi_img: np.ndarray, filled_mask_u8: np.ndarray
  ) -> Image.Image:
    """Feathers `filled_mask_u8` and composites `roi_img` onto a canvas."""
    canvas = self._blank_crop_canvas()
    if (
        roi_img.shape[0] <= 0
        or roi_img.shape[1] <= 0
        or filled_mask_u8.shape[0] <= 0
        or filled_mask_u8.shape[1] <= 0
    ):
      return Image.fromarray(canvas)

    dilated = cv2.dilate(
        filled_mask_u8, np.ones((5, 5), np.uint8), iterations=1
    )
    alpha = (
        cv2.GaussianBlur(dilated, (5, 5), 0).astype(np.float32)[
            :, :, np.newaxis
        ]
        / 255.0
    )
    bg_color = np.array(self._bg_color, dtype=np.float32)
    blended = (
        roi_img.astype(np.float32) * alpha + bg_color * (1.0 - alpha)
    ).astype(np.uint8)

    canvas_h, canvas_w = canvas.shape[:2]
    blend_h, blend_w = blended.shape[:2]
    scale = min(canvas_w / blend_w, canvas_h / blend_h)
    resized_w = min(canvas_w, max(1, int(blend_w * scale)))
    resized_h = min(canvas_h, max(1, int(blend_h * scale)))
    resized = cv2.resize(
        blended, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
    )
    offset_x = (canvas_w - resized_w) // 2
    offset_y = (canvas_h - resized_h) // 2
    canvas[offset_y : offset_y + resized_h, offset_x : offset_x + resized_w] = (
        resized
    )
    return Image.fromarray(canvas)

  def _finish_crop(
      self, roi_img: np.ndarray, roi_mask: np.ndarray
  ) -> Image.Image:
    """Hole-fills, feathers, and composites a cropped ROI onto a canvas."""
    if (
        roi_img.shape[0] <= 0
        or roi_img.shape[1] <= 0
        or roi_mask.shape[0] <= 0
        or roi_mask.shape[1] <= 0
    ):
      return Image.fromarray(self._blank_crop_canvas())
    filled = self._fill_mask_holes(roi_mask).astype(np.uint8) * 255
    return self._composite_roi_onto_canvas(roi_img, filled)

  def _extract_blended_crop(
      self, image: Image.Image, state: dict[str, Any], idx: int
  ) -> Image.Image:
    """Generates a soft-edged crop from a full-frame mask and image."""
    img_arr = np.array(image)
    raw_mask_array = state["masks"][idx].numpy()
    squeezed_mask = np.squeeze(raw_mask_array)
    if squeezed_mask.ndim != 2 or squeezed_mask.size == 0:
      return Image.fromarray(self._blank_crop_canvas())

    box = state["boxes"][idx].tolist()
    height, width = squeezed_mask.shape
    x_min, y_min, x_max, y_max = self._roi_bounds(box, height, width)
    if x_max <= x_min or y_max <= y_min:
      return Image.fromarray(self._blank_crop_canvas())

    mask = self._fill_mask_holes(squeezed_mask)
    roi_img = img_arr[y_min:y_max, x_min:x_max]
    roi_mask = mask[y_min:y_max, x_min:x_max].astype(np.uint8) * 255
    return self._composite_roi_onto_canvas(roi_img, roi_mask)

  def _fill_mask_holes(self, mask: np.ndarray) -> np.ndarray:
    """Fills interior mask cavities via flood-fill from the padded border."""
    mask_u8 = np.asarray(mask).astype(np.uint8) * 255
    height, width = mask_u8.shape
    padded = np.zeros((height + 2, width + 2), dtype=np.uint8)
    padded[1 : height + 1, 1 : width + 1] = mask_u8

    flood_filled = padded.copy()
    cv2.floodFill(flood_filled, mask=None, seedPoint=(0, 0), newVal=255)
    holes = cv2.bitwise_not(flood_filled[1 : height + 1, 1 : width + 1])
    return cv2.bitwise_or(mask_u8, holes).astype(bool)
