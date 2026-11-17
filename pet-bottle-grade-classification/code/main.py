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

"""PET Bottle Grade Classification Pipeline orchestrator."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import dataclasses
import glob
from multiprocessing import pool as mp_pool
import os
from typing import Any

import config_loader
import dinov3_classifier
import numpy as np
from PIL import Image
import rfdetr_detector
import tqdm
import track_manager
import utils
import visualization_utils

logger = utils.get_logger()

_LOG_FILE_NAME = "pipeline.log"


@dataclasses.dataclass
class FrameResult:
  """Per-frame output for live edge UI rendering and batch monitoring.

  Attributes:
    frame_name: Identifier or filename of the processed frame.
    detections: List of per-object dictionaries containing `tracker_id`,
      `bbox_xyxy`, `detection_confidence`, and live `verdict` (`final_class`,
      `category`, `confidence`, `vote_count`, `num_crops_classified`,
      `is_provisional`).
    batch_summary: Current hardware-bracketed batch statistics (`accepted_count`
      for `grade1` vs `rejected_count` for `grade3`, percentages, and per-class
      breakdown).
    annotated_frame_bgr: Optional BGR `np.ndarray` with bounding boxes and live
      grade verdicts rendered for UI display.
  """

  frame_name: str
  detections: list[dict[str, Any]]
  batch_summary: dict[str, Any]
  annotated_frame_bgr: np.ndarray | None = None


class PETBottlePipeline:
  """Orchestrates image processing, object tracking, and classification."""

  def __init__(
      self,
      config_path: str,
      overlay_paths: tuple[str, ...] = (),
      overrides: dict[str, Any] | None = None,
      batch_signal_fn: Callable[[], bool | str | None] | None = None,
  ) -> None:
    """Initializes pipeline components based on the configuration file.

    Models are loaded once here and reused across all subfolders or streaming
    batches.

    Args:
      config_path: Path to the YAML configuration file.
      overlay_paths: Optional sequence of overlay YAML paths merged in order.
      overrides: Optional dictionary of in-memory overrides merged last.
      batch_signal_fn: Optional hardware callback polled on each `process_frame`
        call. Returning `True` or a batch ID string starts/continues a batch;
        returning `False` stops and finalizes the current batch.
    """
    self._config = config_loader.PipelineConfig.from_yaml(
        config_path, overlay_paths, overrides
    )
    self._batch_signal_fn = batch_signal_fn

    prompt_str = self._config.detection.active_prompt
    self._prompt_config = self._config.detection.configs[prompt_str]

    rfdetr_cfg = self._config.models.rfdetr
    detector_device = rfdetr_cfg.device
    logger.info("Using device: %s", detector_device)
    logger.info(
        "Loading RF-DETR (%s) from %s ...",
        rfdetr_cfg.model_class,
        rfdetr_cfg.checkpoint_path,
    )
    self._detector = rfdetr_detector.RFDETRDetector(
        checkpoint_path=rfdetr_cfg.checkpoint_path,
        device=detector_device,
        prompt_config=self._prompt_config,
        predict_threshold=rfdetr_cfg.predict_threshold,
        candidate_classes=rfdetr_cfg.candidate_classes,
        model_class=rfdetr_cfg.model_class,
        resolution=rfdetr_cfg.resolution,
        merge_contained=rfdetr_cfg.merge_contained,
    )
    logger.info(
        "RF-DETR ready (threshold=%s, class filter=%s, merge=%s).",
        rfdetr_cfg.predict_threshold,
        "off"
        if rfdetr_cfg.candidate_classes is None
        else list(rfdetr_cfg.candidate_classes),
        rfdetr_cfg.merge_contained,
    )

    logger.info(
        "Loading DINOv3 classifier (%s) from %s ...",
        self._config.models.dinov3.model_name,
        self._config.models.dinov3.checkpoint_path,
    )
    self._classifier = dinov3_classifier.DINOv3Classifier(
        config=self._config.models.dinov3,
        class_names=self._config.classes,
        device=detector_device,
    )
    logger.info("DINOv3 classifier ready.")

    self._stream_tracker = track_manager.TrackManager(
        tracking_config=self._config.tracking,
        prompt_config=self._prompt_config,
        vis_config=self._config.visualization,
        collapsed_categories=self._config.collapsed_categories,
        classifier=self._classifier,
    )
    self._stream_visualizer = visualization_utils.PipelineVisualizer(
        config=self._config.visualization,
        collapsed_categories=self._config.collapsed_categories,
        out_video_path=os.path.join(
            self._config.paths.output_root_directory,
            self._config.paths.output_video_filename,
        ),
    )

  # --- Live edge streaming & hardware-bracketed batch API ------------------

  def start_batch(self, batch_id: str | None = None) -> str:
    """Starts a new hardware-bracketed statistical sampling batch."""
    return self._stream_tracker.start_batch(batch_id)

  def stop_batch(self, flush_active_tracks: bool = True) -> dict[str, Any]:
    """Stops the active batch, commits in-flight tracks, and flushes memory."""
    summary = self._stream_tracker.stop_batch(
        flush_active_tracks=flush_active_tracks
    )
    utils.flush_memory()
    return summary

  def get_batch_summary(
      self, include_active_tracks: bool = True
  ) -> dict[str, Any]:
    """Returns current `grade1` (accept) vs `grade3` (reject) batch counts."""
    return self._stream_tracker.get_batch_summary(
        include_active_tracks=include_active_tracks
    )

  def _apply_hardware_batch_signal(self, signal: bool | str | None) -> None:
    """Applies a hardware batch toggle signal to `_stream_tracker`."""
    if signal is None:
      return
    current = self._stream_tracker.get_batch_summary(
        include_active_tracks=False
    )
    is_active = bool(current["is_active"])
    current_id = str(current["batch_id"])

    if isinstance(signal, str):
      if not signal:
        if is_active:
          self.stop_batch(flush_active_tracks=True)
      elif not is_active:
        self.start_batch(signal)
      elif signal != current_id:
        self.stop_batch(flush_active_tracks=True)
        self.start_batch(signal)
    elif bool(signal) and not is_active:
      self.start_batch()
    elif not bool(signal) and is_active:
      self.stop_batch(flush_active_tracks=True)

  def process_frame(
      self,
      frame_or_path: str | np.ndarray | Image.Image,
      frame_name: str = "frame",
      input_is_bgr: bool = True,
      annotate: bool = False,
      batch_signal: bool | str | None = None,
  ) -> FrameResult:
    """Processes a single frame for low-latency edge streaming and live UI.

    Args:
      frame_or_path: Filesystem path, BGR/RGB `np.ndarray` from a camera SDK, or
        `PIL.Image.Image`.
      frame_name: Identifier for logging and crop metadata.
      input_is_bgr: When `frame_or_path` is a 3-channel `np.ndarray`, whether
        its channel order is OpenCV BGR (True) or RGB (False).
      annotate: When True, renders bounding boxes and live classification
        verdicts onto `FrameResult.annotated_frame_bgr`.
      batch_signal: Optional hardware batch signal override (`True` / batch ID
        string to start or continue a batch, `False` to stop the current batch).
        If None and `batch_signal_fn` was provided at init, `batch_signal_fn()`
        is polled.

    Returns:
      `FrameResult` with live per-object detections/verdicts, batch summary
      statistics, and optional annotated BGR frame.
    """
    effective_signal = (
        batch_signal
        if batch_signal is not None
        else (self._batch_signal_fn() if self._batch_signal_fn else None)
    )
    self._apply_hardware_batch_signal(effective_signal)

    if isinstance(frame_or_path, str) and frame_name == "frame":
      frame_name = os.path.basename(frame_or_path)

    short_side = self._prompt_config.max_short_side
    resized_image, rgb_array = utils.prepare_frame(
        frame_or_path, max_short_side=short_side, input_is_bgr=input_is_bgr
    )
    prompt = self._config.detection.active_prompt
    state = self._detector.detect(resized_image, prompt)
    detections = self._detector.to_supervision_detections(state)
    detections, _ = self._stream_tracker.update_and_extract_crops(
        detections,
        state,
        resized_image,
        frame_name,
        classifier=self._classifier,
        rgb_array=rgb_array,
    )

    verdicts = self._stream_tracker.track_verdicts
    frame_detections: list[dict[str, Any]] = []
    if len(detections) > 0:
      boxes = detections.xyxy.tolist()
      confs = (
          detections.confidence.tolist()
          if detections.confidence is not None
          else [None] * len(detections)
      )
      ids = (
          detections.tracker_id.tolist()
          if detections.tracker_id is not None
          else [-1] * len(detections)
      )
      for tracker_id, box, conf in zip(ids, boxes, confs):
        tid = int(tracker_id)
        frame_detections.append({
            "tracker_id": tid,
            "bbox_xyxy": [float(coord) for coord in box],
            "detection_confidence": float(conf) if conf is not None else None,
            "verdict": verdicts.get(tid),
        })

    annotated_bgr = None
    if annotate:
      annotated_bgr = self._stream_visualizer.annotate_frame(
          rgb_array, detections, track_verdicts=verdicts
      )

    return FrameResult(
        frame_name=frame_name,
        detections=frame_detections,
        batch_summary=self._stream_tracker.get_batch_summary(
            include_active_tracks=True
        ),
        annotated_frame_bgr=annotated_bgr,
    )

  def run(self) -> None:
    """Executes the pipeline over every immediate subfolder of the input dir."""
    input_root = self._config.paths.input_image_directory
    output_root = self._config.paths.output_root_directory

    subfolders = self._discover_subfolders(input_root)
    if not subfolders:
      logger.warning(
          "No subfolders found in %s. Nothing to process.", input_root
      )
      return

    utils.ensure_directories_exist([output_root])
    logger.info(
        "Found %d subfolder(s) to process under %s", len(subfolders), input_root
    )

    for subfolder_path in subfolders:
      subfolder_name = os.path.basename(subfolder_path)
      subfolder_output_dir = os.path.join(output_root, subfolder_name)
      try:
        self._process_subfolder(subfolder_path, subfolder_output_dir)
      except Exception:
        logger.exception(
            "Subfolder '%s' failed. Skipping to next.",
            subfolder_name,
        )
        continue

    logger.info("Pipeline completed for all subfolders.")

  def _process_subfolder(
      self, input_subfolder: str, output_subfolder: str
  ) -> None:
    """Runs the per-frame loop and classification for a single subfolder.

    Tracks are independent per subfolder: a fresh `TrackManager` and
    `PipelineVisualizer` are instantiated for every call. A dedicated log
    file is attached for the duration of this subfolder's processing.

    Args:
      input_subfolder: Path to the input subfolder containing image frames.
      output_subfolder: Path to the output subfolder where results, logs, and
        intermediate artifacts will be written.
    """
    subfolder_name = os.path.basename(input_subfolder)

    frame_output_dir = os.path.join(
        output_subfolder, self._config.paths.output_frame_subfolder
    )
    grid_output_dir = os.path.join(
        output_subfolder, self._config.paths.track_grid_subfolder
    )
    video_output_path = os.path.join(
        output_subfolder, self._config.paths.output_video_filename
    )
    log_file_path = os.path.join(output_subfolder, _LOG_FILE_NAME)

    utils.ensure_directories_exist([output_subfolder])
    directories_to_create = []
    if self._config.visualization.save_frames:
      directories_to_create.append(frame_output_dir)
    if self._config.visualization.save_track_grids:
      directories_to_create.append(grid_output_dir)
    utils.ensure_directories_exist(directories_to_create)

    file_handler = utils.attach_file_handler(log_file_path)
    try:
      logger.info("Processing subfolder: %s", subfolder_name)

      image_paths = self._collect_image_paths(input_subfolder)
      if not image_paths:
        logger.warning(
            "No images found in subfolder '%s'. Skipping.", subfolder_name
        )
        return

      logger.info("Found %d image(s) in %s", len(image_paths), subfolder_name)

      tracker = track_manager.TrackManager(
          tracking_config=self._config.tracking,
          prompt_config=self._prompt_config,
          vis_config=self._config.visualization,
          collapsed_categories=self._config.collapsed_categories,
          classifier=self._classifier,
      )
      tracker.reset()
      visualizer = visualization_utils.PipelineVisualizer(
          config=self._config.visualization,
          collapsed_categories=self._config.collapsed_categories,
          out_video_path=video_output_path,
      )

      self._run_frame_loop(image_paths, tracker, visualizer, frame_output_dir)

      visualizer.close_video()
      utils.flush_memory()

      track_predictions = tracker.classify_all_tracks(
          self._classifier,
          self._config.models.dinov3.classification_batch_size,
      )
      if tracker.late_records:
        logger.warning(
            "%d crop record(s) arrived for already-released tracks; their"
            " ballots may differ from release_finished_tracks=false.",
            tracker.late_records,
        )
      track_summary = visualizer.save_track_grids(
          track_predictions, tracker.resolve_track_label, grid_output_dir
      )
      if self._config.tracking.enable:
        visualizer.print_summary(
            track_summary, input_subfolder, self._config.classes
        )
      else:
        logger.info("Tracking disabled: skipping per-subfolder summary.")

      logger.info("Finished subfolder: %s", subfolder_name)
    finally:
      utils.detach_file_handler(file_handler)

  def _run_frame_loop(
      self,
      image_paths: list[str],
      tracker: track_manager.TrackManager,
      visualizer: visualization_utils.PipelineVisualizer,
      frame_output_dir: str,
  ) -> None:
    """Iterates over image frames, running detection, tracking, and rendering.

    Args:
      image_paths: Sorted list of image file paths to process.
      tracker: Per-subfolder `TrackManager` instance.
      visualizer: Per-subfolder `PipelineVisualizer` instance.
      frame_output_dir: Directory where annotated frames are saved.
    """
    prompt = self._config.detection.active_prompt
    stride = max(1, int(self._config.detection.frame_stride))
    if stride > 1:
      image_paths = image_paths[::stride]
    progress_bar = tqdm.tqdm(image_paths, desc="Tracking")

    workers = self._config.detection.prefetch_workers
    short_side = self._prompt_config.max_short_side

    thread_pool = None
    try:
      if workers > 0:
        thread_pool = mp_pool.ThreadPool(workers)
        frame_iter = thread_pool.imap(
            lambda path: utils.prepare_frame(path, short_side),
            image_paths,
            chunksize=1,
        )
      else:
        frame_iter = (
            utils.prepare_frame(path, short_side) for path in image_paths
        )

      for frame_index, (image_path, (resized_image, rgb_array)) in enumerate(
          zip(progress_bar, frame_iter)
      ):
        state = self._detector.detect(resized_image, prompt)
        self._consume_frame(
            state,
            resized_image,
            rgb_array,
            image_path,
            frame_index,
            tracker,
            visualizer,
            frame_output_dir,
            progress_bar,
        )
    finally:
      if thread_pool is not None:
        thread_pool.terminate()
        thread_pool.join()

  def _consume_frame(
      self,
      state: dict[str, Any],
      resized_image: Image.Image,
      rgb_array: np.ndarray,
      image_path: str,
      frame_index: int,
      tracker: track_manager.TrackManager,
      visualizer: visualization_utils.PipelineVisualizer,
      frame_output_dir: str,
      progress_bar: Any,
  ) -> None:
    """Executes sequential per-frame tracking, crop extraction, and rendering."""
    detections = self._detector.to_supervision_detections(state)

    detections, unassigned_scores = tracker.update_and_extract_crops(
        detections,
        state,
        resized_image,
        os.path.basename(image_path),
        classifier=self._classifier,
        rgb_array=rgb_array,
    )

    if unassigned_scores:
      formatted_scores = ", ".join(
          f"{score:.3f}" for score in unassigned_scores
      )
      progress_bar.write(
          f"  frame {frame_index:06d} unassigned scores: {formatted_scores}"
      )

    frame_output_path = os.path.join(
        frame_output_dir, os.path.basename(image_path)
    )
    visualizer.annotate_and_write_frame(
        resized_image,
        detections,
        frame_output_path,
        track_verdicts=tracker.track_verdicts,
        rgb_array=rgb_array,
    )

    del resized_image, rgb_array, state, detections

  def _collect_image_paths(self, directory: str) -> list[str]:
    """Collects and sorts image file paths matching configured extensions.

    Args:
      directory: Directory to scan for image files (non-recursive).

    Returns:
      Sorted list of image file paths.
    """
    image_paths = []
    for extension_pattern in self._config.detection.image_file_extensions:
      image_paths.extend(glob.glob(os.path.join(directory, extension_pattern)))
    return sorted(image_paths)

  def _discover_subfolders(self, root_directory: str) -> list[str]:
    """Returns sorted paths of immediate child directories under `root_directory`."""
    if not os.path.isdir(root_directory):
      logger.error("Input directory does not exist: %s", root_directory)
      return []

    entries = os.listdir(root_directory)
    subfolders = [
        os.path.join(root_directory, entry)
        for entry in entries
        if os.path.isdir(os.path.join(root_directory, entry))
    ]
    return sorted(subfolders)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses command-line arguments for the PET bottle grading pipeline.

  Args:
    argv: Optional sequence of CLI arguments. When None, `argparse` reads from
      `sys.argv[1:]`.

  Returns:
    Parsed `argparse.Namespace` containing `--config`, `--overlay`,
    `--input-dir`, and `--output-dir`.
  """
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--config",
      default="configs/pipeline.yaml",
      help="Path to the pipeline YAML config (default: configs/pipeline.yaml).",
  )
  parser.add_argument(
      "--overlay",
      action="append",
      default=[],
      help=(
          "YAML merged on top of --config, e.g. calibrate.py's"
          " calibration_overlay.yaml. Repeatable."
      ),
  )
  parser.add_argument(
      "--input-dir", help="Overrides paths.input_image_directory."
  )
  parser.add_argument(
      "--output-dir", help="Overrides paths.output_root_directory."
  )
  return parser.parse_args(argv)


def main() -> None:
  """Parses CLI arguments and runs the PET bottle grading pipeline."""
  cli_args = parse_args()
  path_overrides = {}
  if cli_args.input_dir:
    path_overrides["input_image_directory"] = os.path.join(
        os.path.abspath(cli_args.input_dir), ""
    )
  if cli_args.output_dir:
    path_overrides["output_root_directory"] = os.path.join(
        os.path.abspath(cli_args.output_dir), ""
    )
  pipeline = PETBottlePipeline(
      config_path=cli_args.config,
      overlay_paths=tuple(cli_args.overlay),
      overrides={"paths": path_overrides} if path_overrides else None,
  )
  pipeline.run()


if __name__ == "__main__":
  main()
