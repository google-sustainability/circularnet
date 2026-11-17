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

"""On-device calibration of frame sampling and belt compensation settings.

Usage:
  python code/calibrate.py --images REF_FRAMES_DIR --config
  configs/pipeline.yaml --out calib/ [--fps 10] [--frames 1500]
  [--budget-ms 100] [--memory-limit-gb 12] [--no-measure]

Steps:
  1. Capture interval -> computes the time budget per captured frame.
  2. Exposure check -> warns when frames look washed out.
  3. Characterise -> runs detector and tracker on every frame to measure
     density, track lengths, belt speed, and lag IoU in image and belt
     coordinates.
  4. Choose settings by rule -> selects candidate frame stride and belt motion
     compensation.
  5. Measure on device -> runs the full pipeline at candidate strides and at
     every frame (reference).
  6. Gates and output -> writes calibration_overlay.yaml, calibration_report.md,
     and calibration.json.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import datetime
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
  sys.path.insert(0, ROOT)

import config_loader

# Empirical calibration thresholds and gates; see README.md for details.
CANDIDATE_STRIDES = (1, 2, 3, 4, 5, 6, 8)
MAX_PAIRS_BELOW = 2.0
MIN_SIGHTINGS = 6
TRACK_LEN_PCT = 50
MIN_BELT_SPEED_PX = 2.0
GATE_RETENTION = 0.95
GATE_MIX_DELTA_PTS = 2.0
HEADROOM = 0.10
EXPOSURE_MAX_BLACK_L = 55
EXPOSURE_MIN_SATURATION = 40
CROWDING_MAX_OVERLAP = 25.0
FIXED_SETTINGS = {
    "tracking": {
        "extraction_stride": 1,
        "max_classified_per_track": 3,
        "crop_extraction": "roi",
        "release_finished_tracks": True,
    },
}


def parse_args() -> argparse.Namespace:
  """Parses command-line arguments for calibration."""
  parser = argparse.ArgumentParser(
      description=__doc__,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument(
      "--images",
      required=True,
      help="Folder of consecutive frames recorded on this device.",
  )
  parser.add_argument(
      "--config",
      required=True,
      help=(
          "Base pipeline config for this site (relative paths resolve from the"
          " current working directory)."
      ),
  )
  parser.add_argument(
      "--out",
      required=True,
      help="Output folder for the overlay, report, and measurement runs.",
  )
  parser.add_argument(
      "--fps",
      type=float,
      help="Capture rate in frames/second if filenames carry no timestamps.",
  )
  parser.add_argument(
      "--frames",
      type=int,
      default=1500,
      help="Use the first N frames (default: 1500).",
  )
  parser.add_argument(
      "--budget-ms",
      type=float,
      help="Override the per-frame time budget in ms (default: capture rate).",
  )
  parser.add_argument(
      "--memory-limit-gb",
      type=float,
      default=None,
      help="Fail memory gate if peak RAM exceeds this limit in GB.",
  )
  parser.add_argument(
      "--no-measure",
      action="store_true",
      help="Stop after choosing settings by rule (step 4).",
  )
  return parser.parse_args()


def say(lines: list[str], message: str = "") -> None:
  """Prints `message` to stdout and appends it to `lines`."""
  print(message, flush=True)
  lines.append(message)


def frame_time(path: str) -> float | None:
  """Extracts a Unix timestamp in seconds from a frame filename, or None."""
  match = re.search(r"(\d{8})_(\d{6})_?(\d{1,3})\.", os.path.basename(path))
  if not match:
    return None
  base_ts = datetime.datetime.strptime(
      match.group(1) + match.group(2), "%Y%m%d%H%M%S"
  ).timestamp()
  return base_ts + int(match.group(3)) / 1000.0


def capture_interval_ms(
    paths: Sequence[str], fps: float | None
) -> tuple[float, str]:
  """Determines the capture interval in milliseconds from timestamps or `--fps`."""
  stamps = [frame_time(path) for path in paths]
  if all(stamp is not None for stamp in stamps):
    gaps = [
        later - earlier
        for earlier, later in zip(stamps, stamps[1:])
        if earlier is not None and later is not None and 0 < later - earlier < 5
    ]
    if gaps:
      return 1000.0 * statistics.median(gaps), "from filename timestamps"
  if fps:
    return 1000.0 / fps, "from --fps"
  raise SystemExit("filenames carry no timestamps; pass --fps")


def exposure(paths: Sequence[str]) -> dict[str, Any]:
  """Measures black level and saturation across a sample of input frames."""
  sample = paths[:: max(1, len(paths) // 40)][:40]
  l_p1_values = []
  l_p50_values = []
  saturation_values = []
  for path in sample:
    image = cv2.imread(path)
    if image is None:
      continue
    resized_h = int(480 * image.shape[0] / image.shape[1])
    image = cv2.resize(image, (480, resized_h))
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0]
    l_p1_values.append(np.percentile(lightness, 1))
    l_p50_values.append(np.percentile(lightness, 50))
    saturation_values.append(
        cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1].mean()
    )
  result: dict[str, Any] = {
      "black_L_p1": float(np.median(l_p1_values)),
      "median_L": float(np.median(l_p50_values)),
      "saturation": float(np.median(saturation_values)),
  }
  result["washed_out"] = (
      result["black_L_p1"] > EXPOSURE_MAX_BLACK_L
      or result["saturation"] < EXPOSURE_MIN_SATURATION
  )
  return result


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
  """Computes intersection-over-union between two `[x1, y1, x2, y2]` boxes."""
  inter_x1 = max(box_a[0], box_b[0])
  inter_y1 = max(box_a[1], box_b[1])
  inter_x2 = min(box_a[2], box_b[2])
  inter_y2 = min(box_a[3], box_b[3])
  inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
  area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
  area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
  union_area = area_a + area_b - inter_area
  return inter_area / union_area if union_area > 0 else 0.0


def overlap_share(xyxy: Sequence[Sequence[float]] | np.ndarray) -> float:
  """Returns percentage of boxes heavily overlapping another box."""
  num_boxes = len(xyxy)
  if num_boxes < 2:
    return 0.0
  boxes = np.asarray(xyxy, dtype=np.float64)
  left_top = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
  right_bottom = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
  inter_area = np.clip(right_bottom - left_top, 0, None).prod(-1)
  box_area = (boxes[:, 2:] - boxes[:, :2]).prod(-1)
  union_area = box_area[:, None] + box_area[None, :] - inter_area
  min_area = np.minimum(box_area[:, None], box_area[None, :])
  with np.errstate(divide="ignore", invalid="ignore"):
    iou_matrix = np.where(union_area > 0, inter_area / union_area, 0)
    containment_matrix = np.where(min_area > 0, inter_area / min_area, 0)
  np.fill_diagonal(iou_matrix, 0)
  np.fill_diagonal(containment_matrix, 0)
  return float(
      100.0 * ((iou_matrix > 0.5) | (containment_matrix > 0.6)).any(1).mean()
  )


def characterise(
    paths: Sequence[str], cfg: Any, out_dir: str
) -> dict[str, Any]:
  """Runs detector and tracker on every frame to characterise belt dynamics."""
  import rfdetr_detector
  import track_manager
  import utils

  prompt_cfg = cfg.detection.configs[cfg.detection.active_prompt]
  rfdetr_cfg = cfg.models.rfdetr
  detector = rfdetr_detector.RFDETRDetector(
      checkpoint_path=rfdetr_cfg.checkpoint_path,
      device=rfdetr_cfg.device,
      prompt_config=prompt_cfg,
      predict_threshold=rfdetr_cfg.predict_threshold,
      candidate_classes=rfdetr_cfg.candidate_classes,
      model_class=rfdetr_cfg.model_class,
      resolution=rfdetr_cfg.resolution,
      merge_contained=rfdetr_cfg.merge_contained,
  )
  tracker = track_manager.TrackManager(
      tracking_config=cfg.tracking,
      prompt_config=prompt_cfg,
      vis_config=cfg.visualization,
  )
  tracker.reset()

  per_frame = []
  overlaps = []
  offsets = []
  boxes: dict[int, dict[int, np.ndarray]] = {}
  keep_frames: dict[int, np.ndarray] = {}

  for frame_idx, path in enumerate(paths):
    image = utils.load_and_resize_image(path, prompt_cfg.max_short_side)
    detections = detector.to_supervision_detections(
        detector.detect(image, cfg.detection.active_prompt)
    )
    per_frame.append(len(detections))
    overlaps.append(overlap_share(detections.xyxy) if len(detections) else 0.0)

    offsets.append(tracker._update_belt_offset(image).copy())
    keep_frames[frame_idx] = detections.xyxy.copy()
    detections = tracker._tracker.update(detections)

    if detections.tracker_id is not None:
      for box, track_id in zip(detections.xyxy, detections.tracker_id):
        if track_id != -1:
          boxes.setdefault(int(track_id), {})[frame_idx] = box
    if (frame_idx + 1) % 100 == 0:
      print(f"  characterised {frame_idx + 1}/{len(paths)} frames", flush=True)

  offsets_arr = np.asarray(offsets)
  iou_threshold = cfg.tracking.bytetrack_minimum_iou_threshold
  num_frames = len(paths)

  def _below_threshold_stats(
      stride_k: int, use_belt: bool
  ) -> tuple[float | None, float | None, int]:
    values = []
    for frame_map in boxes.values():
      for frame_j, box_j in frame_map.items():
        box_k = frame_map.get(frame_j + stride_k)
        if box_k is None:
          continue
        if use_belt:
          shift_j = offsets_arr[frame_j]
          shift_k = offsets_arr[frame_j + stride_k]
          box_j = box_j - np.concatenate([shift_j, shift_j])
          box_k = box_k - np.concatenate([shift_k, shift_k])
        values.append(iou(box_j, box_k))
    if not values:
      return None, None, 0
    values_arr = np.asarray(values)
    return (
        float(100.0 * (values_arr < iou_threshold).mean()),
        float(np.median(values_arr)),
        len(values),
    )

  lag = {
      stride_k: {
          "image": _below_threshold_stats(stride_k, False),
          "belt": _below_threshold_stats(stride_k, True),
      }
      for stride_k in CANDIDATE_STRIDES
      if stride_k > 1
  }
  complete_lengths = [
      len(frame_map)
      for frame_map in boxes.values()
      if min(frame_map) > 0 and max(frame_map) < num_frames - 1
  ]
  all_lengths = [len(frame_map) for frame_map in boxes.values()]
  steps = (
      np.linalg.norm(np.diff(offsets_arr, axis=0), axis=1)
      if num_frames > 1
      else np.zeros(1)
  )
  per_frame_arr = np.asarray(per_frame)

  overlays_dir = os.path.join(out_dir, "overlays")
  os.makedirs(overlays_dir, exist_ok=True)
  sorted_indices = np.argsort(per_frame_arr)
  picks = {
      "median": int(sorted_indices[len(per_frame_arr) // 2]),
      "p90": int(sorted_indices[int(0.9 * (len(per_frame_arr) - 1))]),
      "max": int(np.argmax(per_frame_arr)),
  }
  for name, frame_idx in picks.items():
    resized_img = utils.load_and_resize_image(
        paths[frame_idx], prompt_cfg.max_short_side
    )
    bgr_canvas = np.array(resized_img)[:, :, ::-1].copy()
    for box in keep_frames[frame_idx]:
      cv2.rectangle(
          bgr_canvas,
          (int(box[0]), int(box[1])),
          (int(box[2]), int(box[3])),
          (0, 255, 0),
          3,
      )
    cv2.rectangle(bgr_canvas, (0, 0), (bgr_canvas.shape[1], 48), (0, 0, 0), -1)
    header_text = (
        f"{name} density: {len(keep_frames[frame_idx])} detections "
        f" {os.path.basename(paths[frame_idx])}"
    )
    cv2.putText(
        bgr_canvas,
        header_text,
        (12, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
    )
    cv2.imwrite(
        os.path.join(overlays_dir, f"density_{name}.jpg"),
        bgr_canvas,
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )

  del detector, tracker
  utils.flush_memory()

  return {
      "frames": num_frames,
      "density": {
          "mean": float(per_frame_arr.mean()),
          "p50": float(np.percentile(per_frame_arr, 50)),
          "p90": float(np.percentile(per_frame_arr, 90)),
          "p99": float(np.percentile(per_frame_arr, 99)),
          "max": int(per_frame_arr.max()),
          "empty_pct": float(100.0 * (per_frame_arr == 0).mean()),
      },
      "overlap_pct_median": float(np.median(overlaps)),
      "tracks": len(all_lengths),
      "track_len": {
          "p10_complete": (
              float(np.percentile(complete_lengths, 10))
              if complete_lengths
              else None
          ),
          "cap_basis": (
              float(np.percentile(complete_lengths, TRACK_LEN_PCT))
              if complete_lengths
              else None
          ),
          "median_complete": (
              float(np.median(complete_lengths)) if complete_lengths else None
          ),
          "complete_tracks": len(complete_lengths),
      },
      "belt_speed_px_per_frame": float(np.median(steps)),
      "lag": {
          stride_k: {
              mode: {
                  "pct_below": stats_tuple[0],
                  "median_iou": stats_tuple[1],
                  "pairs": stats_tuple[2],
              }
              for mode, stats_tuple in mode_dict.items()
          }
          for stride_k, mode_dict in lag.items()
      },
      "iou_threshold": iou_threshold,
  }


def choose(characterisation: Mapping[str, Any]) -> dict[str, Any]:
  """Selects frame stride and belt compensation from characterisation stats."""

  def _max_ok(mode: str) -> int:
    best = 1
    for stride_k in CANDIDATE_STRIDES[1:]:
      pct = characterisation["lag"][stride_k][mode]["pct_below"]
      if pct is None or pct > MAX_PAIRS_BELOW:
        break
      best = stride_k
    return best

  stride_img = _max_ok("image")
  stride_belt = _max_ok("belt")
  use_belt = (
      stride_belt > stride_img
      and characterisation["belt_speed_px_per_frame"] >= MIN_BELT_SPEED_PX
  )
  stride_track = stride_belt if use_belt else stride_img
  basis = characterisation["track_len"]["cap_basis"]
  stride_len = max(1, int(basis // MIN_SIGHTINGS)) if basis else 1
  stride_max = max(1, min(stride_track, stride_len))
  stride_max = max(
      stride_k for stride_k in CANDIDATE_STRIDES if stride_k <= stride_max
  )
  coords_name = "belt" if use_belt else "image"
  if basis:
    reason = (
        f"tracking allows stride {stride_track} ({coords_name} coordinates);"
        f" track length (p{TRACK_LEN_PCT} {basis:.0f} frames,"
        f" {MIN_SIGHTINGS} sightings each) allows stride {stride_len}"
    )
  else:
    reason = (
        f"tracking allows stride {stride_track}; no complete tracks to bound"
        " by length"
    )
  return {
      "stride_image": stride_img,
      "stride_belt": stride_belt,
      "belt_motion_compensation": bool(use_belt),
      "stride_by_length": stride_len,
      "stride_max": stride_max,
      "reason": reason,
  }


def peak_rss_poll(proc: subprocess.Popen[Any]) -> float | None:
  """Polls `/proc` for a child process's peak resident RAM in GB."""
  peak_kb = 0
  status_path = f"/proc/{proc.pid}/status"
  while proc.poll() is None:
    try:
      with open(status_path, "r", encoding="utf-8") as file_handle:
        for line in file_handle:
          if line.startswith("VmRSS:"):
            peak_kb = max(peak_kb, int(line.split()[1]))
    except OSError:
      break
    time.sleep(1)
  return peak_kb / (1024.0**2) if peak_kb else None


def folder_seconds(log_path: str) -> float | None:
  """Extracts subfolder processing time in seconds from `pipeline.log`."""
  with open(log_path, "r", encoding="utf-8") as file_handle:
    text = file_handle.read()
  start_match = re.search(r"\[(.*?)\] INFO Processing subfolder", text)
  end_match = re.search(r"\[(.*?)\] INFO Finished subfolder", text)
  if not (start_match and end_match):
    return None
  time_format = "%Y-%m-%d %H:%M:%S"
  start_dt = datetime.datetime.strptime(start_match.group(1), time_format)
  end_dt = datetime.datetime.strptime(end_match.group(1), time_format)
  return (end_dt - start_dt).total_seconds()


def run_pipeline(
    config: str,
    frames_root: str,
    name: str,
    out_dir: str,
    stride: int,
    belt: bool,
) -> dict[str, Any]:
  """Runs `main.py` at a given `stride` and collects timing/accuracy metrics."""
  overlay = {
      "detection": {"frame_stride": stride},
      "tracking": dict(
          FIXED_SETTINGS["tracking"], belt_motion_compensation=belt
      ),
      "visualization": {
          "save_track_grids": False,
          "save_frames": False,
          "save_video": False,
          "save_per_crop_predictions": True,
      },
  }
  run_dir = os.path.join(out_dir, "runs", f"stride_{stride}")
  shutil.rmtree(run_dir, ignore_errors=True)
  os.makedirs(run_dir)
  overlay_path = os.path.join(run_dir, "overlay.yaml")
  with open(overlay_path, "w", encoding="utf-8") as overlay_file:
    yaml.safe_dump(overlay, overlay_file, sort_keys=False)

  cmd = [
      sys.executable,
      os.path.join(ROOT, "main.py"),
      "--config",
      config,
      "--overlay",
      overlay_path,
      "--input-dir",
      frames_root,
      "--output-dir",
      os.path.join(run_dir, "out"),
  ]
  run_log_path = os.path.join(run_dir, "run.log")
  with open(run_log_path, "w", encoding="utf-8") as log_file:
    proc = subprocess.Popen(
        cmd, cwd=os.getcwd(), stdout=log_file, stderr=subprocess.STDOUT
    )
    peak_gb = peak_rss_poll(proc)
    return_code = proc.wait()

  result: dict[str, Any] = {
      "stride": stride,
      "rc": return_code,
      "peak_gb": peak_gb,
  }
  ballots_path = os.path.join(run_dir, "out", name, "per_crop_predictions.json")
  pipeline_log_path = os.path.join(run_dir, "out", name, "pipeline.log")
  if return_code or not os.path.exists(ballots_path):
    result["error"] = f"run failed (rc={return_code}); see {run_log_path}"
    return result

  with open(ballots_path, "r", encoding="utf-8") as ballots_file:
    ballots = json.load(ballots_file)
  result["tracks"] = len(ballots)
  reject_count = sum(
      item["resolved"].endswith("grade3") for item in ballots.values()
  )
  result["reject_pct"] = 100.0 * reject_count / max(1, len(ballots))
  result["seconds"] = folder_seconds(pipeline_log_path)
  return result


def collect_calibration_frames(
    images_dir: str, max_frames: int = 1500
) -> list[str]:
  """Discovers and validates at least 300 sorted calibration frame paths.

  Args:
    images_dir: Directory containing consecutive recorded frame images.
    max_frames: Maximum number of leading frames to retain.

  Returns:
    Sorted list of up to `max_frames` image file paths.

  Raises:
    ValueError: If fewer than 300 frames are found in `images_dir`.
  """
  discovered_paths: list[str] = []
  for ext in ("*.jpg", "*.jpeg", "*.png"):
    discovered_paths.extend(glob.glob(os.path.join(images_dir, ext)))
  paths = sorted(discovered_paths)[:max_frames]
  if len(paths) < 300:
    raise ValueError(
        f"need at least 300 consecutive frames, found {len(paths)} in"
        f" {images_dir}"
    )
  return paths


def evaluate_stride_gates(
    run_info: Mapping[str, Any],
    budget_ms: float,
    memory_limit_gb: float | None = None,
) -> dict[str, bool]:
  """Evaluates latency, track-retention, grade-mix, and RAM gates for a run.

  Args:
    run_info: Per-stride measurement dictionary containing `ms`, `retention`,
      `mix_delta`, and `peak_gb`.
    budget_ms: Maximum allowed latency per captured frame in milliseconds.
    memory_limit_gb: Optional upper bound on peak resident RAM in gigabytes.
      When None, the memory gate is unconstrained and always passes.

  Returns:
    Dictionary mapping each gate name (`budget`, `retention`, `mix`, `memory`)
    to whether it passed.
  """
  return {
      "budget": run_info.get("ms") is not None and run_info["ms"] <= budget_ms,
      "retention": (
          run_info.get("retention") is not None
          and run_info["retention"] >= GATE_RETENTION
      ),
      "mix": (
          run_info.get("mix_delta") is not None
          and run_info["mix_delta"] <= GATE_MIX_DELTA_PTS
      ),
      "memory": (
          memory_limit_gb is None
          or (run_info.get("peak_gb") or 0) <= memory_limit_gb
      ),
  }


def _report_exposure_section(
    lines: list[str], paths: Sequence[str]
) -> dict[str, Any]:
  """Measures frame exposure and appends the Markdown exposure section."""
  say(lines, "\n## Exposure")
  exposure_stats = exposure(paths)
  say(
      lines,
      f"Black level (Lab L, 1st pct) {exposure_stats['black_L_p1']:.0f},"
      f" median lightness {exposure_stats['median_L']:.0f}, saturation"
      f" {exposure_stats['saturation']:.0f}.",
  )
  if exposure_stats["washed_out"]:
    say(
        lines,
        "**WARN: frames look washed out** (black level above"
        f" {EXPOSURE_MAX_BLACK_L} or saturation below"
        f" {EXPOSURE_MIN_SATURATION}). Accuracy on clean bottles fell sharply"
        " on such frames. Fix exposure on the camera and re-run calibration.",
    )
  else:
    say(lines, "OK.")
  return exposure_stats


def _report_characterisation_section(
    lines: list[str],
    paths: Sequence[str],
    cfg: config_loader.PipelineConfig,
    out_dir: str,
) -> dict[str, Any]:
  """Characterises belt dynamics and appends the Markdown report section."""
  say(lines, "\n## Belt characterisation (detector + tracker on every frame)")
  char_stats = characterise(paths, cfg, out_dir)
  density = char_stats["density"]
  say(
      lines,
      f"Detections per frame: mean {density['mean']:.1f}, p90"
      f" {density['p90']:.0f}, p99 {density['p99']:.0f}, max {density['max']},"
      f" empty {density['empty_pct']:.1f}%.",
  )
  p10_complete = char_stats["track_len"]["p10_complete"] or 0
  median_complete = char_stats["track_len"]["median_complete"] or 0
  say(
      lines,
      f"Tracks {char_stats['tracks']}; complete tracks"
      f" {char_stats['track_len']['complete_tracks']}, length p10"
      f" {p10_complete:.0f} / median {median_complete:.0f} frames. Belt speed"
      f" {char_stats['belt_speed_px_per_frame']:.1f} px/frame.",
  )
  say(
      lines,
      "Heavily overlapping boxes (median frame):"
      f" {char_stats['overlap_pct_median']:.1f}%.",
  )
  if char_stats["overlap_pct_median"] > CROWDING_MAX_OVERLAP:
    say(
        lines,
        f"**WARN: crowded belt** (over {CROWDING_MAX_OVERLAP:.0f}%). On piled"
        " material the detector finds only part of the bottles. Check"
        " overlays/ before trusting these settings.",
    )
  say(
      lines,
      "Check overlays/density_*.jpg: each visible bottle should have one box.",
  )
  say(
      lines,
      "\n| stride (every k-th frame) | box pairs below IoU"
      f" {char_stats['iou_threshold']}, image coords | belt coords |",
  )
  say(lines, "|---|---|---|")
  for stride_k, lag_entry in char_stats["lag"].items():
    img_pct = lag_entry["image"]["pct_below"]
    belt_pct = lag_entry["belt"]["pct_below"]
    img_str = "n/a" if img_pct is None else f"{img_pct:.1f}%"
    belt_str = "n/a" if belt_pct is None else f"{belt_pct:.1f}%"
    say(lines, f"| {stride_k} | {img_str} | {belt_str} |")
  return char_stats


def _stage_reference_frames(
    out_dir: str, paths: Sequence[str]
) -> tuple[str, str]:
  """Links or copies `paths` into a temporary single-session folder."""
  frames_root = os.path.join(out_dir, "_frames")
  session_name = "reference_capture"
  shutil.rmtree(frames_root, ignore_errors=True)
  os.makedirs(os.path.join(frames_root, session_name))
  for path in paths:
    dst = os.path.join(frames_root, session_name, os.path.basename(path))
    try:
      os.symlink(os.path.abspath(path), dst)
    except OSError:
      shutil.copy(path, dst)
  return frames_root, session_name


def _populate_derived_run_metrics(
    runs: Mapping[int, dict[str, Any]], num_frames: int
) -> None:
  """Computes `ms`, `retention`, and `mix_delta` in place for valid runs."""
  ref_run = runs[1]
  for run_info in runs.values():
    if "error" in run_info:
      continue
    run_info["ms"] = (
        1000.0 * run_info["seconds"] / num_frames
        if run_info.get("seconds")
        else None
    )
    run_info["retention"] = (
        run_info["tracks"] / max(1, ref_run.get("tracks", 0))
        if "tracks" in ref_run
        else None
    )
    run_info["mix_delta"] = (
        abs(run_info["reject_pct"] - ref_run["reject_pct"])
        if "reject_pct" in ref_run
        else None
    )


def _format_measurement_table(
    lines: list[str],
    runs: Mapping[int, Mapping[str, Any]],
    budget_ms: float,
) -> None:
  """Appends the Markdown stride benchmark table to `lines`."""
  say(
      lines,
      "| stride | ms per captured frame | keeps up | peak RAM | bottles | vs"
      " every frame | reject share |",
  )
  say(lines, "|---|---|---|---|---|---|---|")
  for stride_k, run_info in runs.items():
    if "error" in run_info:
      say(lines, f"| {stride_k} | {run_info['error']} | | | | | |")
      continue
    ms_val = run_info.get("ms")
    retention_val = run_info.get("retention")
    peak_gb = run_info.get("peak_gb")
    ms_str = f"{ms_val:.0f}" if ms_val else "n/a"
    up_str = f"{100 * min(1.0, budget_ms / ms_val):.0f}%" if ms_val else "n/a"
    pk_str = f"{peak_gb:.1f} GB" if peak_gb else "n/a"
    ret_str = (
        f"{100 * retention_val:.0f}%" if retention_val is not None else "n/a"
    )
    say(
        lines,
        f"| {stride_k} | {ms_str} | {up_str} | {pk_str} |"
        f" {run_info['tracks']} | {ret_str} | {run_info['reject_pct']:.1f}% |",
    )


def measure_candidate_strides(
    config_path: str,
    paths: Sequence[str],
    out_dir: str,
    proposed_stride: int,
    use_belt: bool,
    budget_ms: float,
    memory_limit_gb: float | None,
    lines: list[str],
) -> tuple[int, list[dict[str, Any]], dict[int, dict[str, bool]]]:
  """Benchmarks candidate strides on device and selects the best gated stride.

  Args:
    config_path: Path to the base pipeline YAML configuration.
    paths: Sequence of calibration frame paths.
    out_dir: Output directory for benchmark runs.
    proposed_stride: Rule-selected maximum candidate stride.
    use_belt: Whether belt motion compensation is enabled.
    budget_ms: Per-captured-frame latency budget in milliseconds.
    memory_limit_gb: Optional peak RAM limit in gigabytes; when None, the memory
      gate always passes.
    lines: Report lines accumulator.

  Returns:
    Tuple `(chosen_stride, measured_runs, gates_by_stride)`.
  """
  say(lines, "\n## Measured on this device (one session)")
  frames_root, session_name = _stage_reference_frames(out_dir, paths)
  smaller = [
      stride_k for stride_k in CANDIDATE_STRIDES if stride_k < proposed_stride
  ]
  extra_stride = {smaller[-1]} if smaller and smaller[-1] > 1 else set()
  strides = sorted({1, proposed_stride} | extra_stride)

  runs: dict[int, dict[str, Any]] = {}
  for stride_k in strides:
    print(f"  measuring stride {stride_k} ...", flush=True)
    runs[stride_k] = run_pipeline(
        config_path, frames_root, session_name, out_dir, stride_k, use_belt
    )

  _populate_derived_run_metrics(runs, len(paths))
  _format_measurement_table(lines, runs, budget_ms)

  gates_by_stride = {
      stride_k: evaluate_stride_gates(run_info, budget_ms, memory_limit_gb)
      for stride_k, run_info in runs.items()
      if "error" not in run_info
  }
  ok_strides = [
      stride_k
      for stride_k, gate_map in gates_by_stride.items()
      if all(gate_map.values())
  ]
  roomy_strides = [
      stride_k
      for stride_k in ok_strides
      if runs[stride_k]["ms"] <= (1.0 - HEADROOM) * budget_ms
  ]
  chosen = proposed_stride
  if roomy_strides:
    chosen = min(roomy_strides)
  elif ok_strides:
    chosen = max(ok_strides)

  gates = gates_by_stride.get(chosen, {})
  say(lines, "\n## Checks for the chosen stride")
  labels = {
      "budget": f"under {budget_ms:.0f} ms per captured frame",
      "retention": (
          f"at least {GATE_RETENTION:.0%} of the bottles tracked at every frame"
      ),
      "mix": (
          f"reject share within {GATE_MIX_DELTA_PTS:.0f} points of every frame"
      ),
      "memory": "peak RAM within --memory-limit-gb",
  }
  for key, label in labels.items():
    status_str = "PASS" if gates.get(key) else "FAIL"
    say(lines, f"- {status_str}: {label}")
  if not ok_strides:
    say(
        lines,
        "\n**No stride passed every check.** If only the budget failed,"
        " lower the capture frame rate (the budget grows with the interval)"
        " or use a faster device, then re-run.",
    )
  return chosen, list(runs.values()), gates_by_stride


def write_calibration_outputs(
    out_dir: str,
    images_dir: str,
    config_path: str,
    interval_ms: float,
    chosen_stride: int,
    belt_motion_compensation: bool,
    lines: list[str],
    result: dict[str, Any],
) -> str:
  """Writes overlay YAML, Markdown report, and JSON calibration summary.

  Args:
    out_dir: Calibration output directory.
    images_dir: Source calibration images directory recorded in the header.
    config_path: Base YAML config path echoed in the run command hint.
    interval_ms: Measured capture interval in milliseconds.
    chosen_stride: Final calibrated `frame_stride`.
    belt_motion_compensation: Final calibrated belt motion compensation toggle.
    lines: Markdown report lines accumulator.
    result: Structured calibration dictionary written to `calibration.json`.

  Returns:
    Filesystem path to the written `calibration_report.md`.
  """
  overlay = {
      "detection": {"frame_stride": int(chosen_stride)},
      "tracking": dict(
          FIXED_SETTINGS["tracking"],
          belt_motion_compensation=belt_motion_compensation,
      ),
  }
  result["chosen_stride"] = int(chosen_stride)
  overlay_out_path = os.path.join(out_dir, "calibration_overlay.yaml")
  with open(overlay_out_path, "w", encoding="utf-8") as file_handle:
    timestamp_str = f"{datetime.datetime.now():%Y-%m-%d %H:%M}"
    file_handle.write(
        f"# calibrate.py {timestamp_str} on {images_dir}\n"
        f"# capture interval {interval_ms:.0f} ms; see calibration_report.md\n"
    )
    yaml.safe_dump(overlay, file_handle, sort_keys=False)
  say(
      lines,
      f"\n## Result\nframe_stride {chosen_stride}, belt_motion_compensation"
      f" {belt_motion_compensation}. Written to calibration_overlay.yaml.",
  )
  say(
      lines,
      f"Run with: python code/main.py --config {config_path} --overlay"
      f" {overlay_out_path}",
  )
  report_path = os.path.join(out_dir, "calibration_report.md")
  with open(report_path, "w", encoding="utf-8") as report_file:
    report_file.write("\n".join(lines) + "\n")
  json_path = os.path.join(out_dir, "calibration.json")
  with open(json_path, "w", encoding="utf-8") as json_file:
    json.dump(result, json_file, indent=2, default=float)
  print(f"\nreport -> {report_path}")
  return report_path


def run_calibration(
    images_dir: str,
    config_path: str,
    out_dir: str,
    *,
    fps: float | None = None,
    max_frames: int = 1500,
    budget_ms: float | None = None,
    memory_limit_gb: float | None = None,
    no_measure: bool = False,
) -> dict[str, Any]:
  """Executes the end-to-end camera and belt calibration workflow.

  Args:
    images_dir: Folder of consecutive frames recorded on the target device.
    config_path: Path to the base pipeline YAML configuration.
    out_dir: Destination folder for calibration overlay, report, and runs.
    fps: Optional capture rate in frames/second when filenames lack timestamps;
      when None, the capture interval is inferred from filename timestamps.
    max_frames: Maximum number of leading frames to analyze.
    budget_ms: Optional override for per-captured-frame time budget in ms; when
      None, defaults to the measured capture interval.
    memory_limit_gb: Optional upper bound on peak resident RAM in GB; when None,
      the memory gate always passes.
    no_measure: When True, skips on-device benchmark runs after rule selection.

  Returns:
    Structured calibration dictionary matching `calibration.json`.
  """
  resolved_out_dir = os.path.abspath(out_dir)
  os.makedirs(resolved_out_dir, exist_ok=True)
  paths = collect_calibration_frames(images_dir, max_frames=max_frames)

  lines: list[str] = []
  cfg = config_loader.PipelineConfig.from_yaml(config_path)

  interval, source = capture_interval_ms(paths, fps)
  effective_budget = budget_ms or interval
  say(
      lines,
      f"# Calibration: {os.path.basename(os.path.normpath(images_dir))}",
  )
  say(
      lines,
      f"\n{len(paths)} frames, capture interval {interval:.0f} ms"
      f" ({1000 / interval:.1f} fps, {source}). Budget"
      f" {effective_budget:.0f} ms per captured frame.",
  )

  exposure_stats = _report_exposure_section(lines, paths)
  char_stats = _report_characterisation_section(
      lines, paths, cfg, resolved_out_dir
  )

  say(lines, "\n## Settings chosen by rule")
  rule_choice = choose(char_stats)
  belt_label = "ON" if rule_choice["belt_motion_compensation"] else "off"
  say(
      lines,
      f"Largest safe stride: {rule_choice['stride_max']}"
      f" ({rule_choice['reason']}). Belt motion compensation: {belt_label}.",
  )

  result: dict[str, Any] = {
      "capture_interval_ms": interval,
      "budget_ms": effective_budget,
      "exposure": exposure_stats,
      "characterisation": char_stats,
      "rules": rule_choice,
      "measured": [],
      "gates": {},
  }
  chosen = int(rule_choice["stride_max"])

  if not no_measure:
    chosen, measured, gates = measure_candidate_strides(
        config_path=config_path,
        paths=paths,
        out_dir=resolved_out_dir,
        proposed_stride=chosen,
        use_belt=rule_choice["belt_motion_compensation"],
        budget_ms=effective_budget,
        memory_limit_gb=memory_limit_gb,
        lines=lines,
    )
    result["measured"] = measured
    result["gates"] = gates

  write_calibration_outputs(
      out_dir=resolved_out_dir,
      images_dir=images_dir,
      config_path=config_path,
      interval_ms=interval,
      chosen_stride=chosen,
      belt_motion_compensation=rule_choice["belt_motion_compensation"],
      lines=lines,
      result=result,
  )
  return result


def main() -> None:
  """Parses CLI flags and executes the calibration workflow."""
  args = parse_args()
  try:
    run_calibration(
        images_dir=args.images,
        config_path=args.config,
        out_dir=args.out,
        fps=args.fps,
        max_frames=args.frames,
        budget_ms=args.budget_ms,
        memory_limit_gb=args.memory_limit_gb,
        no_measure=args.no_measure,
    )
  except ValueError as err:
    raise SystemExit(str(err)) from err


if __name__ == "__main__":
  main()
