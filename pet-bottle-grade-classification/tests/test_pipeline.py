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

"""Unit tests for the PET Bottle Grade Classification pipeline."""

from __future__ import annotations

import importlib
import os
import pickle
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import yaml

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SUBPROJECT_ROOT = os.path.dirname(_TESTS_DIR)
_CODE_DIR = os.path.join(_SUBPROJECT_ROOT, "code")
if _CODE_DIR not in sys.path:
  sys.path.insert(0, _CODE_DIR)

# Provide lightweight stub modules for optional GPU/third-party packages if not
# installed in a CPU-only test environment so pure-Python and NumPy/OpenCV logic
# can be tested.
for _mod_name in ("supervision", "torch", "tqdm"):
  if _mod_name not in sys.modules:
    try:
      importlib.import_module(_mod_name)
    except ImportError:
      sys.modules[_mod_name] = types.ModuleType(_mod_name)

if not hasattr(sys.modules["supervision"], "ByteTrack"):

  class _StubByteTrack:
    """Minimal ByteTrack stub for CPU unit tests."""

    def __init__(self, **kwargs: Any) -> None:
      self.max_time_lost = 30
      self.kwargs = kwargs

    def update_with_detections(self, detections: Any) -> Any:
      return detections

    def reset(self) -> None:
      pass

  class _StubAnnotator:
    """Minimal annotator stub for CPU unit tests."""

    def annotate(
        self, scene: np.ndarray, detections: Any, labels: Any = None
    ) -> np.ndarray:
      del detections, labels
      return scene

  sys.modules["supervision"].ByteTrack = _StubByteTrack
  sys.modules["supervision"].Detections = object
  sys.modules["supervision"].BoxAnnotator = _StubAnnotator
  sys.modules["supervision"].LabelAnnotator = _StubAnnotator

if not hasattr(sys.modules["tqdm"], "tqdm"):

  class _StubTqdm:
    """Minimal tqdm stub for CPU unit tests."""

    def __init__(self, iterable: Any = None, **kwargs: Any) -> None:
      del kwargs
      self._iterable = iterable or []

    def __iter__(self) -> Any:
      return iter(self._iterable)

    def set_postfix_str(self, text: str) -> None:
      del text

    def close(self) -> None:
      pass

  sys.modules["tqdm"].tqdm = _StubTqdm

if not hasattr(sys.modules["torch"], "Tensor"):
  sys.modules["torch"].Tensor = object
  sys.modules["torch"].float32 = "float32"
  sys.modules["torch"].float16 = "float16"
  sys.modules["torch"].device = lambda dev: types.SimpleNamespace(type=str(dev))
  sys.modules["torch"].load = lambda *args, **kwargs: {}
  sys.modules["torch"].hub = types.SimpleNamespace(
      load=lambda *args, **kwargs: None
  )
  sys.modules["torch"].cuda = types.SimpleNamespace(
      is_available=lambda: False, empty_cache=lambda: None
  )
  sys.modules["torch"].no_grad = lambda: (lambda fn: fn)
  sys.modules["torch"].nn = types.SimpleNamespace(Module=object, Linear=object)
  sys.modules["torch"].nn.functional = types.SimpleNamespace()
  sys.modules["torch.nn"] = sys.modules["torch"].nn
  sys.modules["torch.nn.functional"] = sys.modules["torch"].nn.functional

if "torchvision" not in sys.modules:
  try:
    importlib.import_module("torchvision")
  except ImportError:
    _tv = types.ModuleType("torchvision")
    _tv_transforms = types.ModuleType("torchvision.transforms")
    _tv_v2 = types.ModuleType("torchvision.transforms.v2")
    _tv_v2.Compose = lambda steps: (lambda img: img)
    _tv_v2.ToImage = lambda: None
    _tv_v2.Resize = lambda *args, **kwargs: None
    _tv_v2.ToDtype = lambda *args, **kwargs: None
    _tv_v2.Normalize = lambda *args, **kwargs: None
    _tv_transforms.v2 = _tv_v2
    _tv.transforms = _tv_transforms
    sys.modules["torchvision"] = _tv
    sys.modules["torchvision.transforms"] = _tv_transforms
    sys.modules["torchvision.transforms.v2"] = _tv_v2

calibrate = importlib.import_module("calibrate")
config_loader = importlib.import_module("config_loader")
dinov3_classifier = importlib.import_module("dinov3_classifier")
image_quality = importlib.import_module("image_quality")
pipeline_main = importlib.import_module("main")
rfdetr_detector = importlib.import_module("rfdetr_detector")
track_manager = importlib.import_module("track_manager")
utils = importlib.import_module("utils")
visualization_utils = importlib.import_module("visualization_utils")


class _FakeTensor:
  """Lightweight tensor stand-in for CPU unit tests."""

  def __init__(self, array: Any) -> None:
    self._array = np.asarray(array)

  def __getitem__(self, idx: int) -> Any:
    return type(self)(self._array[idx])

  def numpy(self) -> np.ndarray:
    return self._array

  def tolist(self) -> Any:
    return self._array.tolist()


class _FakeBatchDetections:
  """Lightweight multi-object `Detections` stand-in for CPU unit tests."""

  def __init__(self, boxes: list[list[float]], tracker_ids: list[int]) -> None:
    self.xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    self.confidence = np.full(len(tracker_ids), 0.9, dtype=np.float32)
    self.tracker_id = np.asarray(tracker_ids, dtype=int)
    self.data: dict[str, Any] = {}

  def __len__(self) -> int:
    return len(self.tracker_id)


class _ConstantClassifier:
  """Classifier test double returning a fixed reject prediction."""

  def predict_batch(self, images: list[Image.Image]) -> list[dict[str, Any]]:
    """Returns fixed reject predictions for each crop in `images`."""
    return [
        {
            "predicted_class": "dirt_jars_grade3",
            "predicted_probability": 95.0,
            "all_probabilities": {"dirt_jars_grade3": 95.0},
        }
        for _ in images
    ]


class _RecordingClassifier:
  """Classifier double recording crop sizes passed to `predict_batch`."""

  def __init__(self) -> None:
    self.crop_sizes: list[tuple[int, int]] = []

  def predict_batch(self, images: list[Image.Image]) -> list[dict[str, Any]]:
    """Records input image sizes and returns clean `grade1` predictions."""
    self.crop_sizes.extend(img.size for img in images)
    return [
        {
            "predicted_class": "clean_jars_grade1",
            "predicted_probability": 90.0,
            "all_probabilities": {"clean_jars_grade1": 90.0},
        }
        for _ in images
    ]


class ConfigLoaderTest(unittest.TestCase):
  """Tests for PipelineConfig loading, overlay merging, and validation."""

  def setUp(self) -> None:
    super().setUp()
    self.base_config_path = os.path.join(
        _SUBPROJECT_ROOT, "configs", "pipeline.yaml"
    )

  def test_load_base_pipeline_yaml(self) -> None:
    """Verifies base pipeline YAML values load into PipelineConfig."""
    cfg = config_loader.PipelineConfig.from_yaml(self.base_config_path)
    self.assertEqual(cfg.models.detector, "rfdetr")
    self.assertEqual(cfg.models.rfdetr.predict_threshold, 0.3)
    self.assertEqual(cfg.models.rfdetr.resolution, 432)
    self.assertEqual(len(cfg.classes), 21)
    self.assertEqual(cfg.detection.frame_stride, 4)
    self.assertEqual(cfg.tracking.max_classified_per_track, 3)
    self.assertEqual(cfg.tracking.crop_extraction, "roi")
    self.assertTrue(cfg.tracking.release_finished_tracks)
    self.assertTrue(cfg.tracking.online_classification)
    self.assertEqual(cfg.tracking.edge_margin_pixels, 15)
    self.assertEqual(cfg.tracking.online_sample_interval_frames, 3)
    self.assertTrue(cfg.collapsed_categories.enable)

  def test_enable_collapsed_categories_on_base_yaml(self) -> None:
    cfg = config_loader.PipelineConfig.from_yaml(
        self.base_config_path,
        overrides={"collapsed_categories": {"enable": True}},
    )
    self.assertTrue(cfg.collapsed_categories.enable)
    self.assertEqual(
        cfg.collapsed_categories.get_category_names(), ["accepted", "rejected"]
    )
    for cls_name in cfg.classes:
      expected = "accepted" if cls_name.endswith("grade1") else "rejected"
      self.assertEqual(
          cfg.collapsed_categories.get_category_for_class(cls_name), expected
      )

  def test_overlay_merge_overrides_only_specified_keys(self) -> None:
    """Verifies overlay YAML files override only specified keys."""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
      yaml.safe_dump(
          {
              "detection": {"frame_stride": 8},
              "tracking": {"belt_motion_compensation": True},
          },
          tmp,
      )
      overlay_path = tmp.name
    self.addCleanup(
        lambda: os.path.exists(overlay_path) and os.remove(overlay_path)
    )

    cfg = config_loader.PipelineConfig.from_yaml(
        self.base_config_path,
        overlay_paths=(overlay_path,),
    )
    self.assertEqual(cfg.detection.frame_stride, 8)
    self.assertTrue(cfg.tracking.belt_motion_compensation)
    self.assertEqual(cfg.detection.prefetch_workers, 2)
    self.assertEqual(cfg.tracking.max_classified_per_track, 3)

  def test_invalid_detector_raises_configuration_error(self) -> None:
    with self.assertRaises(config_loader.ConfigurationError):
      config_loader.PipelineConfig.from_yaml(
          self.base_config_path,
          overrides={"models": {"detector": "invalid_detector"}},
      )


class CalibrateRulesTest(unittest.TestCase):
  """Tests for timestamp parsing, IoU, overlap share, and calibration rules."""

  def test_frame_time_parses_padded_and_unpadded_milliseconds(self) -> None:
    time_1 = calibrate.frame_time("img_20261005_165400_050.jpg")
    time_2 = calibrate.frame_time("img_20261005_165400_250.jpg")
    self.assertIsNotNone(time_1)
    self.assertIsNotNone(time_2)
    self.assertAlmostEqual(time_2 - time_1, 0.200, places=3)

  def test_capture_interval_ms_from_timestamps(self) -> None:
    paths = [
        "/data/img_20261005_165400_000.jpg",
        "/data/img_20261005_165400_100.jpg",
        "/data/img_20261005_165400_200.jpg",
    ]
    interval_ms, source = calibrate.capture_interval_ms(paths, fps=None)
    self.assertAlmostEqual(interval_ms, 100.0, places=2)
    self.assertEqual(source, "from filename timestamps")

  def test_iou_and_overlap_share(self) -> None:
    self.assertAlmostEqual(calibrate.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
    self.assertAlmostEqual(calibrate.iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
    self.assertAlmostEqual(
        calibrate.overlap_share([[0, 0, 10, 10], [20, 20, 30, 30]]), 0.0
    )
    self.assertAlmostEqual(
        calibrate.overlap_share([[0, 0, 10, 10], [0, 0, 10, 10]]), 100.0
    )

  def test_choose_enables_belt_compensation_when_belt_allows_larger_stride(
      self,
  ) -> None:
    """Verifies belt motion compensation is enabled when it increases stride."""
    lag = {}
    for stride_k in calibrate.CANDIDATE_STRIDES:
      if stride_k == 1:
        continue
      lag[stride_k] = {
          "image": {
              "pct_below": 0.5 if stride_k <= 2 else 15.0,
              "median_iou": 0.4,
              "pairs": 100,
          },
          "belt": {
              "pct_below": 0.5 if stride_k <= 5 else 10.0,
              "median_iou": 0.6,
              "pairs": 100,
          },
      }
    char_stats = {
        "lag": lag,
        "belt_speed_px_per_frame": 12.0,
        "track_len": {"cap_basis": 36.0},
    }
    rule_decision = calibrate.choose(char_stats)
    self.assertEqual(rule_decision["stride_image"], 2)
    self.assertEqual(rule_decision["stride_belt"], 5)
    self.assertTrue(rule_decision["belt_motion_compensation"])
    self.assertEqual(rule_decision["stride_by_length"], 6)
    self.assertEqual(rule_decision["stride_max"], 5)

  def test_evaluate_stride_gates_and_frame_collection(self) -> None:
    """Verifies stride gate thresholds and minimum calibration frame checks."""
    passing_run = {
        "ms": 85.0,
        "retention": 0.97,
        "mix_delta": 1.2,
        "peak_gb": 6.5,
    }
    gates = calibrate.evaluate_stride_gates(
        passing_run, budget_ms=100.0, memory_limit_gb=8.0
    )
    self.assertEqual(
        gates,
        {"budget": True, "retention": True, "mix": True, "memory": True},
    )

    failing_ram = dict(passing_run, peak_gb=9.5)
    self.assertFalse(
        calibrate.evaluate_stride_gates(
            failing_ram, budget_ms=100.0, memory_limit_gb=8.0
        )["memory"]
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaisesRegex(
          ValueError, "at least 300 consecutive frames"
      ):
        calibrate.collect_calibration_frames(tmpdir, max_frames=500)


class TrackManagerTest(unittest.TestCase):
  """Tests for middle-half crop selection and majority/confidence voting."""

  def setUp(self) -> None:
    super().setUp()
    base_config_path = os.path.join(
        _SUBPROJECT_ROOT, "configs", "pipeline.yaml"
    )
    cfg = config_loader.PipelineConfig.from_yaml(base_config_path)
    self.tracker = track_manager.TrackManager(
        tracking_config=cfg.tracking,
        prompt_config=cfg.detection.configs[cfg.detection.active_prompt],
        vis_config=cfg.visualization,
    )

  def test_select_for_classification_spreads_across_middle_half(self) -> None:
    records = [{"frame_name": f"f_{idx:02d}.jpg"} for idx in range(12)]

    selected = self.tracker._select_for_classification(records)

    self.assertEqual(len(selected), 3)
    self.assertEqual(
        [rec["frame_name"] for rec in selected],
        ["f_03.jpg", "f_05.jpg", "f_08.jpg"],
    )

  def test_select_for_classification_short_track_returns_all(self) -> None:
    records = [{"frame_name": f"f_{idx:02d}.jpg"} for idx in range(2)]

    selected = self.tracker._select_for_classification(records)

    self.assertEqual(len(selected), 2)

  def test_resolve_track_label_majority_and_confidence_tiebreak(self) -> None:
    """Verifies majority vote and summed-confidence tie-breaking."""
    preds_majority = [
        {"predicted_class": "clean_jars_grade1", "predicted_probability": 60.0},
        {"predicted_class": "clean_jars_grade1", "predicted_probability": 65.0},
        {"predicted_class": "dirt_jars_grade3", "predicted_probability": 99.0},
    ]
    cls_name, votes = self.tracker.resolve_track_label(preds_majority)
    self.assertEqual(cls_name, "clean_jars_grade1")
    self.assertEqual(votes, 2)

    preds_tie = [
        {"predicted_class": "clean_jars_grade1", "predicted_probability": 80.0},
        {"predicted_class": "dirt_jars_grade3", "predicted_probability": 92.0},
    ]
    cls_name_tie, votes_tie = self.tracker.resolve_track_label(preds_tie)
    self.assertEqual(cls_name_tie, "dirt_jars_grade3")
    self.assertEqual(votes_tie, 1)

  def test_fill_mask_holes_fills_interior_cavity(self) -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    mask[4:6, 4:6] = False

    filled = self.tracker._fill_mask_holes(mask)

    self.assertTrue(filled[4, 4])
    self.assertTrue(filled[5, 5])
    self.assertFalse(filled[0, 0])

  def test_finish_crop_and_make_record_on_synthetic_frame(self) -> None:
    """Verifies crop blending and record construction on a synthetic frame."""
    arr = np.zeros((80, 100, 3), dtype=np.uint8)
    arr[20:60, 30:70] = [40, 180, 220]
    frame_img = Image.fromarray(arr)
    roi_img = arr[20:60, 30:70]
    roi_mask = np.ones((40, 40), dtype=bool)


    crop = self.tracker._finish_crop(roi_img, roi_mask)

    self.assertEqual(crop.size, (256, 256))

    class _FakeTensor:
      """Lightweight tensor stand-in for testing `_make_record`."""

      def __init__(self, array: Any) -> None:
        self._array = np.asarray(array)

      def numpy(self) -> np.ndarray:
        return self._array

      def tolist(self) -> Any:
        return self._array.tolist()

    full_mask = np.zeros((80, 100), dtype=bool)
    full_mask[20:60, 30:70] = True
    state = {
        "boxes": [_FakeTensor([30.0, 20.0, 70.0, 60.0])],
        "masks": [_FakeTensor(full_mask)],
    }

    record = self.tracker._make_record(frame_img, arr, state, 0, "img_001.jpg")

    self.assertEqual(record["frame_name"], "img_001.jpg")
    self.assertEqual(record["crop"].size, (256, 256))

  def test_online_classification_provisional_and_interior_refinement(
      self,
  ) -> None:
    """Verifies instant first-crop verdict and border-provisional replacement."""
    base_config_path = os.path.join(
        _SUBPROJECT_ROOT, "configs", "pipeline.yaml"
    )
    cfg = config_loader.PipelineConfig.from_yaml(base_config_path)

    class _FakeTensor:
      """Lightweight tensor stand-in."""

      def __init__(self, array: Any) -> None:
        self._array = np.asarray(array)

      def __getitem__(self, idx: int) -> Any:
        return type(self)(self._array[idx])

      def numpy(self) -> np.ndarray:
        return self._array

      def tolist(self) -> Any:
        return self._array.tolist()

    class _FakeDetections:
      """Lightweight Detections stand-in."""

      def __init__(self, box: list[float], tracker_id: int) -> None:
        self.xyxy = np.asarray([box], dtype=np.float32)
        self.confidence = np.asarray([0.95], dtype=np.float32)
        self.tracker_id = np.asarray([tracker_id], dtype=int)
        self.data: dict[str, Any] = {}

      def __len__(self) -> int:
        return len(self.xyxy)

    class _SequenceClassifier:
      """Returns pre-programmed predictions for successive crops."""

      def __init__(self, responses: list[tuple[str, float]]) -> None:
        self._responses = list(responses)
        self.calls = 0

      def predict_batch(
          self, images: list[Image.Image]
      ) -> list[dict[str, Any]]:
        """Returns programmed class predictions for each image in `images`."""
        results = []
        for _ in images:
          cls_name, prob = self._responses[
              min(self.calls, len(self._responses) - 1)
          ]
          self.calls += 1
          results.append({
              "predicted_class": cls_name,
              "predicted_probability": prob,
              "all_probabilities": {cls_name: prob},
          })
        return results

    classifier = _SequenceClassifier([
        ("dirt_jars_grade3", 70.0),
        ("clean_jars_grade1", 92.0),
        ("clean_jars_grade1", 94.0),
        ("clean_jars_grade1", 96.0),
    ])
    tracker = track_manager.TrackManager(
        tracking_config=cfg.tracking,
        prompt_config=cfg.detection.configs[cfg.detection.active_prompt],
        vis_config=cfg.visualization,
        collapsed_categories=cfg.collapsed_categories,
        classifier=classifier,
    )

    arr = np.zeros((100, 120, 3), dtype=np.uint8)
    arr[20:60, 2:100] = [50, 160, 210]
    frame_img = Image.fromarray(arr)
    full_mask = np.ones((100, 120), dtype=bool)

    # Frame 0: Bottle enters near left border (x_min=2 < edge_margin_pixels=15).
    # Should classify immediately for the live UI, marked is_provisional=True.
    border_box = [2.0, 20.0, 42.0, 60.0]
    state_0 = {
        "boxes": _FakeTensor([border_box]),
        "masks": [_FakeTensor(full_mask)],
    }
    tracker.update_and_extract_crops(
        _FakeDetections(border_box, 7),
        state_0,
        frame_img,
        "f_00.jpg",
        rgb_array=arr,
    )
    verdict_0 = tracker.get_track_verdict(7)
    self.assertIsNotNone(verdict_0)
    self.assertEqual(verdict_0["final_class"], "dirt_jars_grade3")
    self.assertEqual(verdict_0["category"], "rejected")
    self.assertTrue(verdict_0["is_provisional"])
    self.assertEqual(classifier.calls, 1)

    # Frame 1: Bottle moves into the unclipped interior (x_min=25 >= 15).
    # First interior crop should classify immediately and replace the
    # provisional border-clipped ballot.
    interior_box = [25.0, 20.0, 65.0, 60.0]
    state_int = {
        "boxes": _FakeTensor([interior_box]),
        "masks": [_FakeTensor(full_mask)],
    }
    tracker.update_and_extract_crops(
        _FakeDetections(interior_box, 7),
        state_int,
        frame_img,
        "f_01.jpg",
        rgb_array=arr,
    )
    verdict_1 = tracker.get_track_verdict(7)
    self.assertIsNotNone(verdict_1)
    self.assertEqual(verdict_1["final_class"], "clean_jars_grade1")
    self.assertEqual(verdict_1["category"], "accepted")
    self.assertFalse(verdict_1["is_provisional"])
    self.assertEqual(verdict_1["num_crops_classified"], 1)
    self.assertEqual(classifier.calls, 2)

    # Frames 2..12: Should sample up to max_classified_per_track=3 interior
    # crops spaced by online_sample_interval_frames=3.
    for frame_idx in range(2, 12):
      tracker.update_and_extract_crops(
          _FakeDetections(interior_box, 7),
          state_int,
          frame_img,
          f"f_{frame_idx:02d}.jpg",
          rgb_array=arr,
      )
    verdict_final = tracker.get_track_verdict(7)
    self.assertIsNotNone(verdict_final)
    self.assertEqual(verdict_final["num_crops_classified"], 3)
    # Total classifier calls: 1 provisional + 3 interior = 4.
    self.assertEqual(classifier.calls, 4)

  def test_hardware_bracketed_batch_control_and_eviction(self) -> None:
    """Verifies start_batch/stop_batch bracketing, no double count, and eviction."""
    base_config_path = os.path.join(
        _SUBPROJECT_ROOT, "configs", "pipeline.yaml"
    )
    cfg = config_loader.PipelineConfig.from_yaml(base_config_path)

    class _FakeTensor:
      """Lightweight tensor stand-in."""

      def __init__(self, array: Any) -> None:
        self._array = np.asarray(array)

      def __getitem__(self, idx: int) -> Any:
        return type(self)(self._array[idx])

      def numpy(self) -> np.ndarray:
        return self._array

      def tolist(self) -> Any:
        return self._array.tolist()

    class _FakeDetections:
      """Lightweight Detections stand-in."""

      def __init__(
          self, boxes: list[list[float]], tracker_ids: list[int]
      ) -> None:
        self.xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.confidence = np.full(len(tracker_ids), 0.9, dtype=np.float32)
        self.tracker_id = np.asarray(tracker_ids, dtype=int)
        self.data: dict[str, Any] = {}

      def __len__(self) -> int:
        return len(self.tracker_id)

    class _FixedClassifier:
      """Returns pre-programmed class names for successive crops."""

      def __init__(self, class_by_call: list[str]) -> None:
        self._classes = class_by_call
        self._idx = 0

      def predict_batch(
          self, images: list[Image.Image]
      ) -> list[dict[str, Any]]:
        """Returns programmed class predictions for each image in `images`."""
        out = []
        for _ in images:
          cls_name = self._classes[min(self._idx, len(self._classes) - 1)]
          self._idx += 1
          out.append({
              "predicted_class": cls_name,
              "predicted_probability": 90.0,
              "all_probabilities": {cls_name: 90.0},
          })
        return out

    classifier = _FixedClassifier([
        "clean_jars_grade1",
        "dirt_jars_grade3",
        "clean_jars_grade1",
    ])
    tracker = track_manager.TrackManager(
        tracking_config=cfg.tracking,
        prompt_config=cfg.detection.configs[cfg.detection.active_prompt],
        vis_config=cfg.visualization,
        collapsed_categories=cfg.collapsed_categories,
        classifier=classifier,
    )

    arr = np.zeros((100, 120, 3), dtype=np.uint8)
    frame_img = Image.fromarray(arr)
    full_mask = np.ones((100, 120), dtype=bool)
    box_a = [20.0, 20.0, 50.0, 60.0]
    box_b = [60.0, 20.0, 95.0, 60.0]

    # Start Batch A via hardware signal.
    self.assertEqual(tracker.start_batch("batch_A"), "batch_A")
    state_two = {
        "boxes": _FakeTensor([box_a, box_b]),
        "masks": [_FakeTensor(full_mask), _FakeTensor(full_mask)],
    }
    tracker.update_and_extract_crops(
        _FakeDetections([box_a, box_b], [101, 102]),
        state_two,
        frame_img,
        "f_00.jpg",
        rgb_array=arr,
    )

    live_summary = tracker.get_batch_summary(include_active_tracks=True)
    self.assertEqual(live_summary["batch_id"], "batch_A")
    self.assertTrue(live_summary["is_active"])
    self.assertEqual(live_summary["total_objects"], 2)
    self.assertEqual(live_summary["accepted_count"], 1)
    self.assertEqual(live_summary["rejected_count"], 1)
    self.assertAlmostEqual(live_summary["accept_pct"], 50.0)
    self.assertAlmostEqual(live_summary["reject_pct"], 50.0)

    # Stop Batch A while tracks 101 and 102 are still on the belt.
    final_a = tracker.stop_batch(flush_active_tracks=True)
    self.assertFalse(final_a["is_active"])
    self.assertEqual(final_a["total_objects"], 2)
    self.assertEqual(final_a["accepted_count"], 1)
    self.assertEqual(final_a["rejected_count"], 1)

    # Start Batch B while track 101 is still on the belt, plus new track 103.
    # Track 101 was already committed to Batch A and must not be double-counted.
    tracker.start_batch("batch_B")
    tracker.update_and_extract_crops(
        _FakeDetections([box_a, box_b], [101, 103]),
        state_two,
        frame_img,
        "f_01.jpg",
        rgb_array=arr,
    )
    summary_b = tracker.get_batch_summary(include_active_tracks=True)
    self.assertEqual(summary_b["batch_id"], "batch_B")
    self.assertEqual(summary_b["total_objects"], 1)
    self.assertEqual(summary_b["accepted_count"], 1)
    self.assertEqual(summary_b["rejected_count"], 0)

    # Advance 40 empty frames so tracks 101, 102, 103 expire (> max_time_lost+2)
    # and verify active track state is evicted from RAM while Batch B retains
    # track 103's committed count.
    empty_state = {"boxes": _FakeTensor(np.zeros((0, 4))), "masks": []}
    for idx in range(40):
      tracker.update_and_extract_crops(
          _FakeDetections([], []),
          empty_state,
          frame_img,
          f"empty_{idx:02d}.jpg",
          rgb_array=arr,
      )

    self.assertEqual(len(tracker._online_ballots), 0)
    self.assertEqual(len(tracker._last_seen), 0)

    self.assertEqual(tracker.track_verdicts, {})
    summary_b_after_evict = tracker.get_batch_summary(
        include_active_tracks=False
    )
    self.assertEqual(summary_b_after_evict["total_objects"], 1)
    self.assertEqual(summary_b_after_evict["accepted_count"], 1)

  def test_inactive_batch_tracks_evicted_without_contaminating_next_batch(
      self,
  ) -> None:
    """Verifies idle-period tracks are evicted before the next batch starts."""
    base_config_path = os.path.join(
        _SUBPROJECT_ROOT, "configs", "pipeline.yaml"
    )
    cfg = config_loader.PipelineConfig.from_yaml(
        base_config_path,
        overrides={"visualization": {"save_per_crop_predictions": True}},
    )
    tracker = track_manager.TrackManager(
        tracking_config=cfg.tracking,
        prompt_config=cfg.detection.configs[cfg.detection.active_prompt],
        vis_config=cfg.visualization,
        collapsed_categories=cfg.collapsed_categories,
        classifier=_ConstantClassifier(),
    )
    tracker.stop_batch(flush_active_tracks=True)

    arr = np.zeros((100, 120, 3), dtype=np.uint8)
    frame_img = Image.fromarray(arr)
    full_mask = np.ones((100, 120), dtype=bool)
    interior_box = [25.0, 20.0, 65.0, 60.0]
    state_one = {
        "boxes": _FakeTensor([interior_box]),
        "masks": [_FakeTensor(full_mask)],
    }
    empty_state = {"boxes": _FakeTensor(np.zeros((0, 4))), "masks": []}

    # Track 200 appears while batch is inactive and expires across 35 empty
    # frames (landing between 10-frame periodic scans).
    tracker.update_and_extract_crops(
        _FakeBatchDetections([interior_box], [200]),
        state_one,
        frame_img,
        "idle_00.jpg",
        rgb_array=arr,
    )
    for idx in range(35):
      tracker.update_and_extract_crops(
          _FakeBatchDetections([], []),
          empty_state,
          frame_img,
          f"idle_empty_{idx:02d}.jpg",
          rgb_array=arr,
      )

    tracker.start_batch("batch_after_idle")
    self.assertEqual(tracker.track_verdicts, {})
    live_next = tracker.get_batch_summary(include_active_tracks=True)
    self.assertEqual(live_next["total_objects"], 0)
    closed_next = tracker.stop_batch(flush_active_tracks=True)
    self.assertEqual(closed_next["total_objects"], 0)

  def test_degenerate_and_sliver_boxes_produce_valid_crops(self) -> None:
    """Verifies empty, out-of-frame, and sliver boxes return valid crops."""
    base_config_path = os.path.join(
        _SUBPROJECT_ROOT, "configs", "pipeline.yaml"
    )
    arr = np.zeros((1000, 200, 3), dtype=np.uint8)
    frame_img = Image.fromarray(arr)
    full_mask = np.ones((1000, 200), dtype=bool)
    degenerate_and_sliver_boxes = [
        [20.0, 20.0, 20.0, 60.0],
        [-50.0, 10.0, -20.0, 50.0],
        [0.0, 0.0, 1.0, 1000.0],
    ]
    state = {
        "boxes": _FakeTensor(degenerate_and_sliver_boxes),
        "masks": [_FakeTensor(full_mask) for _ in range(3)],
    }

    for crop_mode in ("roi", "full_frame"):
      cfg = config_loader.PipelineConfig.from_yaml(
          base_config_path,
          overrides={
              "detection": {
                  "configs": {
                      "bottles and containers": {"crop_buffer_pixels": 0}
                  }
              },
              "tracking": {"crop_extraction": crop_mode},
          },
      )
      classifier = _RecordingClassifier()
      tracker = track_manager.TrackManager(
          tracking_config=cfg.tracking,
          prompt_config=cfg.detection.configs[cfg.detection.active_prompt],
          vis_config=cfg.visualization,
          collapsed_categories=cfg.collapsed_categories,
          classifier=classifier,
      )
      tracker.update_and_extract_crops(
          _FakeBatchDetections(degenerate_and_sliver_boxes, [1, 2, 3]),
          state,
          frame_img,
          "edge_cases.jpg",
          rgb_array=arr,
      )
      self.assertEqual(classifier.crop_sizes, [(256, 256)] * 3)


class DetectorAndCliRegressionTest(unittest.TestCase):
  """Tests for transitive box merging, safe checkpoint loading, and CLI args."""

  def test_group_contained_boxes_resolves_multi_hop_absorption(self) -> None:
    """Verifies transitive A->B->C containment merges into a single group."""
    # Box 1 is inside Box 0 (absorbed into 0 first), and Box 0 is inside Box 2
    # (absorbed into 2 second). All three must group under root Box 2.
    boxes = np.asarray(
        [
            [10.0, 10.0, 50.0, 50.0],
            [20.0, 20.0, 30.0, 30.0],
            [0.0, 0.0, 100.0, 100.0],
        ],
        dtype=np.float32,
    )
    groups = rfdetr_detector.group_contained_boxes(
        boxes, merge_overlap_threshold=0.7
    )
    self.assertEqual(groups, [[0, 1, 2]])

  def test_main_parse_args_defaults_to_configs_pipeline_yaml(self) -> None:
    parsed = pipeline_main.parse_args([])
    self.assertEqual(parsed.config, "configs/pipeline.yaml")

  def test_dinov3_classifier_enforces_weights_only_true(self) -> None:
    """Verifies torch.load uses weights_only=True and wraps UnpicklingError."""
    base_config_path = os.path.join(
        _SUBPROJECT_ROOT, "configs", "pipeline.yaml"
    )
    cfg = config_loader.PipelineConfig.from_yaml(base_config_path)

    with mock.patch.object(
        dinov3_classifier.torch,
        "load",
        side_effect=pickle.UnpicklingError("unsafe global"),
    ) as mock_load:
      with self.assertRaisesRegex(
          dinov3_classifier.ClassifierError, "weights_only=True"
      ):
        dinov3_classifier.DINOv3Classifier(
            config=cfg.models.dinov3,
            class_names=cfg.classes,
            device="cpu",
        )
      mock_load.assert_called_once()
      self.assertTrue(mock_load.call_args.kwargs.get("weights_only"))


class SyntheticFrameIntegrationTest(unittest.TestCase):
  """End-to-end tests using synthetic conveyor frames on disk."""

  def test_image_resize_quality_stats_and_track_grid_rendering(self) -> None:
    """Verifies image resizing, quality metrics, and track grid rendering."""
    base_config_path = os.path.join(
        _SUBPROJECT_ROOT, "configs", "pipeline.yaml"
    )
    cfg = config_loader.PipelineConfig.from_yaml(
        base_config_path,
        overrides={
            "collapsed_categories": {"enable": True},
            "visualization": {
                "save_track_grids": True,
                "save_per_crop_predictions": True,
            },
        },
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      synth_arr = np.full((240, 320, 3), 120, dtype=np.uint8)
      synth_arr[60:180, 100:200] = [30, 200, 50]
      frame_path = os.path.join(tmpdir, "img_20261005_165400_100.jpg")
      Image.fromarray(synth_arr).save(frame_path)

      resized = utils.load_and_resize_image(frame_path, max_short_side=120)
      self.assertEqual(resized.size, (160, 120))

      # Also verify in-memory BGR np.ndarray frame preparation.
      pil_from_bgr, rgb_from_bgr = utils.prepare_frame(
          synth_arr, max_short_side=120, input_is_bgr=True
      )
      self.assertEqual(pil_from_bgr.size, (160, 120))
      self.assertEqual(rgb_from_bgr.shape, (120, 160, 3))

      quality_stats = image_quality.stats(frame_path)
      self.assertIsNotNone(quality_stats)
      self.assertEqual(quality_stats["w"], 320)
      self.assertEqual(quality_stats["h"], 240)
      self.assertIn("sharp", quality_stats)

      out_dir = os.path.join(tmpdir, "results", "track_grids")
      visualizer = visualization_utils.PipelineVisualizer(
          config=cfg.visualization,
          collapsed_categories=cfg.collapsed_categories,
          out_video_path=os.path.join(tmpdir, "results", "out.mp4"),
      )

      class _FakeDetectionsForLabels:
        """Minimal Detections stand-in for testing label formatting."""

        def __init__(self) -> None:
          self.xyxy = np.asarray([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
          self.tracker_id = np.asarray([4], dtype=int)
          self.confidence = np.asarray([0.92], dtype=np.float32)

        def __len__(self) -> int:
          return 1

      annotated = visualizer.annotate_frame(
          rgb_from_bgr,
          _FakeDetectionsForLabels(),
          track_verdicts={
              4: {
                  "final_class": "clean_jars_grade1",
                  "category": "accepted",
                  "confidence": 95.0,
                  "is_provisional": False,
              }
          },
      )
      self.assertEqual(annotated.shape, (120, 160, 3))
      crop_img = resized.crop((40, 20, 100, 80))
      water_class = "clean_PET_water_bottles_without_label_cap_ring_grade1"
      track_preds = {
          1: [{
              "crop": crop_img,
              "frame_name": "img_20261005_165400_100.jpg",
              "predicted_class": water_class,
              "predicted_probability": 94.5,
              "all_probabilities": {water_class: 94.5},
          }]
      }
      tracker = track_manager.TrackManager(
          tracking_config=cfg.tracking,
          prompt_config=cfg.detection.configs[cfg.detection.active_prompt],
          vis_config=cfg.visualization,
      )
      summary = visualizer.save_track_grids(
          track_preds, tracker.resolve_track_label, out_dir
      )
      self.assertIn(1, summary)
      self.assertEqual(summary[1]["final_class"], water_class)
      self.assertEqual(summary[1]["category"], "accepted")
      self.assertTrue(os.path.isfile(summary[1]["output_path"]))
      self.assertTrue(
          os.path.isfile(
              os.path.join(tmpdir, "results", "per_crop_predictions.json")
          )
      )


if __name__ == "__main__":
  unittest.main()
