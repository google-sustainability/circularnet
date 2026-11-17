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

"""Rendering, plotting, video writing, and summary utilities."""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
import json
import math
import os
from typing import Any

import config_loader
import cv2
import numpy as np
from PIL import Image
import supervision
import tqdm
import utils

logger = utils.get_logger()


class PipelineVisualizer:
  """Manages file I/O, frame annotation, grid generation, and summaries."""

  def __init__(
      self,
      config: config_loader.VisualizationConfig,
      collapsed_categories: config_loader.CollapsedCategoriesConfig,
      out_video_path: str,
  ) -> None:
    """Initializes the visualizer.

    Args:
      config: Visualization-specific configuration.
      collapsed_categories: Optional grouping of fine-grained classes into
        broader categories.
      out_video_path: Filesystem path where the annotated MP4 will be written
        when `save_video` is true.
    """
    self._config = config
    self._collapsed_categories = collapsed_categories
    self._box_annotator = supervision.BoxAnnotator()
    self._label_annotator = supervision.LabelAnnotator()
    self._video_path = out_video_path
    self._video_writer: cv2.VideoWriter | None = None

  def annotate_frame(
      self,
      image_or_rgb: Image.Image | np.ndarray,
      detections: Any,
      track_verdicts: Mapping[int, Mapping[str, Any]] | None = None,
  ) -> np.ndarray:
    """Renders bounding boxes and live classification verdicts onto a frame.

    Args:
      image_or_rgb: RGB `PIL.Image.Image` or RGB `np.ndarray` `(H, W, 3)`.
      detections: `supervision.Detections` for the current frame.
      track_verdicts: Optional mapping from `tracker_id` to its live verdict
        dictionary (`final_class`, `category`, `confidence`, `is_provisional`).

    Returns:
      Annotated BGR `np.ndarray` suitable for UI streaming or OpenCV encoding.
    """
    rgb_array = (
        image_or_rgb
        if isinstance(image_or_rgb, np.ndarray)
        else np.asarray(image_or_rgb)
    )
    frame_bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    annotated = self._box_annotator.annotate(
        scene=frame_bgr, detections=detections
    )
    labels = self._build_labels(detections, track_verdicts=track_verdicts)
    return self._label_annotator.annotate(
        scene=annotated, detections=detections, labels=labels
    )

  def annotate_and_write_frame(
      self,
      image: Image.Image,
      detections: Any,
      frame_path: str,
      track_verdicts: Mapping[int, Mapping[str, Any]] | None = None,
      rgb_array: np.ndarray | None = None,
  ) -> np.ndarray | None:
    """Draws bounding boxes onto the frame and saves based on config toggles.

    Args:
      image: Resized RGB `PIL.Image.Image` for the current frame.
      detections: `supervision.Detections` for the current frame.
      frame_path: Destination file path where the annotated frame is written
        when `save_frames` is enabled.
      track_verdicts: Optional mapping from `tracker_id` to its live verdict
        dictionary; when None, labels omit classification verdicts.
      rgb_array: Optional pre-converted RGB `np.ndarray` matching `image` to
        avoid an extra array copy; when None, `image` is converted directly.

    Returns:
      The annotated BGR `np.ndarray`, or None when neither `save_frames` nor
      `save_video` is enabled in the visualization configuration.
    """
    if not self._config.save_frames and not self._config.save_video:
      return None

    source = rgb_array if rgb_array is not None else image
    annotated = self.annotate_frame(
        source, detections, track_verdicts=track_verdicts
    )

    if self._config.save_frames:
      cv2.imwrite(frame_path, annotated)

    if self._config.save_video:
      if self._video_writer is None:
        height, width = annotated.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._video_writer = cv2.VideoWriter(
            self._video_path,
            fourcc,
            self._config.output_video_fps,
            (width, height),
        )
      self._video_writer.write(annotated)
    return annotated

  def close_video(self) -> None:
    """Releases the video writer buffer if open."""
    if self._video_writer is not None:
      self._video_writer.release()

  def save_track_grids(
      self,
      track_predictions: Mapping[int, Sequence[dict[str, Any]]],
      resolve_fn: Callable[[Sequence[dict[str, Any]]], tuple[str, int]],
      out_dir: str,
  ) -> dict[int, dict[str, Any]]:
    """Resolves labels and renders composite prediction grids per track.

    Args:
      track_predictions: Mapping from `tracker_id` to its per-crop prediction
        list.
      resolve_fn: Callable returning `(final_class, vote_count)` for a sequence
        of per-crop predictions.
      out_dir: Root directory under which track-grid PNGs are saved.

    Returns:
      Mapping from `tracker_id` to a summary dictionary containing
      `final_class`, `category`, `vote_count`, and `output_path`.
    """
    summary: dict[int, dict[str, Any]] = {}
    sorted_ids = sorted(track_predictions.keys())

    desc = (
        "Saving track grids"
        if self._config.save_track_grids
        else "Resolving track labels"
    )
    progress_bar = tqdm.tqdm(sorted_ids, desc=desc, unit="track")

    tile_size = int(
        self._config.track_grid_thumbnail_size_inches
        * self._config.track_grid_dpi
    )
    img_size = int(tile_size * 0.75)
    header_height = 80
    cols = self._config.track_grid_columns_per_row

    ballots = {} if self._config.save_per_crop_predictions else None

    for tracker_id in progress_bar:
      per_crop_preds = track_predictions[tracker_id]
      if not per_crop_preds:
        continue

      final_class, votes = resolve_fn(per_crop_preds)
      if ballots is not None:
        ballots[int(tracker_id)] = {
            "resolved": final_class,
            "votes": int(votes),
            "crops": [
                {
                    "class": pred["predicted_class"],
                    "conf": float(pred["predicted_probability"]),
                    "frame": pred.get("frame_name"),
                    "probs": {
                        key: float(val)
                        for key, val in (
                            pred.get("all_probabilities") or {}
                        ).items()
                    },
                }
                for pred in per_crop_preds
            ],
        }
      if self._config.save_classified_crops:
        parent_dir = os.path.dirname(out_dir.rstrip(os.sep)) or out_dir
        crop_dir = os.path.join(parent_dir, "classified_crops", final_class)
        os.makedirs(crop_dir, exist_ok=True)
        for crop_idx, pred in enumerate(per_crop_preds):
          stem = os.path.splitext(pred.get("frame_name") or "frame")[0]
          crop_filename = (
              f"track_{int(tracker_id):04d}_{crop_idx}_{stem}_"
              f"{pred['predicted_class']}_"
              f"{float(pred['predicted_probability']):.1f}.png"
          )
          pred["crop"].save(os.path.join(crop_dir, crop_filename))
      progress_bar.set_postfix_str(f"track {tracker_id:04d} -> {final_class}")

      category = self._collapsed_categories.get_category_for_class(final_class)
      path = "N/A (grids disabled)"

      if self._config.save_track_grids:
        count = len(per_crop_preds)
        num_cols = min(count, cols)
        num_rows = math.ceil(count / num_cols)

        grid_w = num_cols * tile_size
        grid_h = num_rows * tile_size + header_height
        grid_canvas = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)

        title = f"Track {tracker_id} | final: {final_class} ({count} crops)"
        cv2.putText(
            grid_canvas,
            title,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

        for idx, pred in enumerate(per_crop_preds):
          row_idx = idx // num_cols
          col_idx = idx % num_cols

          x_offset = col_idx * tile_size
          y_offset = header_height + (row_idx * tile_size)

          tile = np.full((tile_size, tile_size, 3), 255, dtype=np.uint8)

          crop_bgr = cv2.cvtColor(np.array(pred["crop"]), cv2.COLOR_RGB2BGR)
          crop_resized = cv2.resize(
              crop_bgr, (img_size, img_size), interpolation=cv2.INTER_LINEAR
          )

          img_x_offset = (tile_size - img_size) // 2
          tile[10 : img_size + 10, img_x_offset : img_x_offset + img_size] = (
              crop_resized
          )

          text_y = img_size + 40
          cv2.putText(
              tile,
              pred["frame_name"],
              (15, text_y),
              cv2.FONT_HERSHEY_SIMPLEX,
              0.5,
              (0, 0, 0),
              1,
              cv2.LINE_AA,
          )
          cv2.putText(
              tile,
              pred["predicted_class"],
              (15, text_y + 25),
              cv2.FONT_HERSHEY_SIMPLEX,
              0.45,
              (0, 0, 0),
              1,
              cv2.LINE_AA,
          )
          cv2.putText(
              tile,
              f"{pred['predicted_probability']:.2f}%",
              (15, text_y + 50),
              cv2.FONT_HERSHEY_SIMPLEX,
              0.5,
              (0, 0, 0),
              1,
              cv2.LINE_AA,
          )

          grid_canvas[
              y_offset : y_offset + tile_size, x_offset : x_offset + tile_size
          ] = tile

        class_dir = self._build_class_output_directory(
            out_dir, category, final_class
        )
        os.makedirs(class_dir, exist_ok=True)
        path = os.path.join(
            class_dir, f"track_{tracker_id:04d}_{final_class}.png"
        )
        cv2.imwrite(path, grid_canvas)

      summary[tracker_id] = {
          "final_class": final_class,
          "category": category,
          "vote_count": votes,
          "output_path": path,
      }

    progress_bar.close()
    if ballots is not None:
      dump_dir = os.path.dirname(out_dir.rstrip(os.sep)) or out_dir
      os.makedirs(dump_dir, exist_ok=True)
      ballots_path = os.path.join(dump_dir, "per_crop_predictions.json")
      with open(ballots_path, "w", encoding="utf-8") as file_handle:
        json.dump(ballots, file_handle)

    return summary

  def print_summary(
      self,
      track_summary: Mapping[int, Mapping[str, Any]],
      input_directory: str,
      class_names: Sequence[str],
  ) -> None:
    """Logs per-class object counts and ground-truth class accuracy."""
    class_counts = collections.Counter(
        item["final_class"] for item in track_summary.values()
    )
    total_objects = sum(class_counts.values())

    logger.info("Folder name: %s", os.path.basename(input_directory))
    logger.info("Total tracked objects: %d", total_objects)

    logger.info("By class:")
    for class_name, count in class_counts.most_common():
      logger.info("  %s: %d", class_name, count)

    self._log_class_accuracy(
        class_counts=class_counts,
        total_objects=total_objects,
        input_directory=input_directory,
        class_names=class_names,
    )

    if self._collapsed_categories.enable:
      self._log_collapsed_category_section(
          track_summary=track_summary,
          total_objects=total_objects,
          input_directory=input_directory,
      )

  def _log_class_accuracy(
      self,
      class_counts: collections.Counter[str],
      total_objects: int,
      input_directory: str,
      class_names: Sequence[str],
  ) -> None:
    """Logs ground-truth class accuracy inferred from the subfolder name."""
    ground_truth_class = self._infer_ground_truth_class(
        input_directory, class_names
    )
    if ground_truth_class is None:
      logger.info(
          "  Class accuracy: N/A (could not infer ground-truth class from"
          " subfolder name)"
      )
    elif total_objects == 0:
      logger.info("  Class accuracy: N/A (no tracked objects)")
    else:
      class_accuracy = class_counts.get(ground_truth_class, 0) / total_objects
      logger.info(
          "  Class accuracy (vs %s): %.2f%%",
          ground_truth_class,
          class_accuracy * 100,
      )

  def _log_collapsed_category_section(
      self,
      track_summary: Mapping[int, Mapping[str, Any]],
      total_objects: int,
      input_directory: str,
  ) -> None:
    """Logs collapsed-category object counts and category accuracy."""
    category_counts = collections.Counter(
        item["category"] for item in track_summary.values()
    )

    logger.info("By collapsed categories:")
    for category_name, count in category_counts.most_common():
      logger.info("  %s: %d", category_name, count)

    category_names = self._collapsed_categories.get_category_names()
    ground_truth_category = self._infer_ground_truth_from_names(
        input_directory, category_names
    )
    if ground_truth_category is None:
      logger.info(
          "  Category accuracy: N/A (could not infer ground-truth category"
          " from subfolder name)"
      )
    elif total_objects == 0:
      logger.info("  Category accuracy: N/A (no tracked objects)")
    else:
      category_accuracy = (
          category_counts.get(ground_truth_category, 0) / total_objects
      )
      logger.info(
          "  Category accuracy (vs %s): %.2f%%",
          ground_truth_category,
          category_accuracy * 100,
      )

  def _infer_ground_truth_class(
      self, input_directory: str, class_names: Sequence[str]
  ) -> str | None:
    """Returns the unique configured class name matching `input_directory`."""
    return self._infer_ground_truth_from_names(input_directory, class_names)

  def _infer_ground_truth_from_names(
      self, input_directory: str, candidate_names: Sequence[str]
  ) -> str | None:
    """Returns the unique candidate appearing in `input_directory` basename."""
    if not candidate_names:
      return None
    subfolder_name = os.path.basename(input_directory).lower()
    matched_names = [
        name for name in candidate_names if name.lower() in subfolder_name
    ]
    if len(matched_names) == 1:
      return matched_names[0]
    return None

  def _build_class_output_directory(
      self, out_dir: str, category: str | None, final_class: str
  ) -> str:
    """Returns the directory path where a track-grid PNG should be saved."""
    if category is None:
      return os.path.join(out_dir, final_class)
    return os.path.join(out_dir, category, final_class)

  def _build_labels(
      self,
      detections: Any,
      track_verdicts: Mapping[int, Mapping[str, Any]] | None = None,
  ) -> list[str]:
    """Formats annotation strings for detected bounding boxes."""
    if len(detections) == 0:
      return []

    ids = (
        list(detections.tracker_id)
        if detections.tracker_id is not None
        else [None] * len(detections)
    )
    confs = (
        list(detections.confidence)
        if detections.confidence is not None
        else [None] * len(detections)
    )

    labels = []
    for tracker_id, conf in zip(ids, confs):
      has_valid_id = tracker_id is not None and int(tracker_id) != -1
      id_str = f"ID {int(tracker_id)}" if has_valid_id else "?"
      verdict = (
          track_verdicts.get(int(tracker_id))
          if (track_verdicts is not None and has_valid_id)
          else None
      )
      if verdict is not None:
        verdict_name = verdict.get("category") or verdict.get(
            "final_class", "?"
        )
        if verdict.get("is_provisional", False):
          verdict_name = f"{verdict_name}*"
        if self._config.show_confidence_in_labels:
          verdict_conf = float(verdict.get("confidence", 0.0))
          labels.append(f"{id_str} | {verdict_name} {verdict_conf:.0f}%")
        else:
          labels.append(f"{id_str} | {verdict_name}")
      elif self._config.show_confidence_in_labels and conf is not None:
        labels.append(f"{id_str} {float(conf):.2f}")
      else:
        labels.append(id_str)
    return labels
