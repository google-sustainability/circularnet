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

"""Loads and validates pipeline configurations using typed data containers."""

from __future__ import annotations

import dataclasses
import os
from typing import Any

import yaml


class ConfigurationError(Exception):
  """Base exception for configuration validation errors."""


@dataclasses.dataclass(frozen=True)
class PathsConfig:
  """Filesystem paths used by the pipeline.

  Attributes:
    input_image_directory: Root directory containing immediate subfolders, each
      holding the image frames of one capture session.
    output_root_directory: Root directory where a per-subfolder result directory
      will be created (mirroring the subfolder name).
    output_frame_subfolder: Name of the per-subfolder folder that stores
      annotated frames.
    output_video_filename: Filename of the annotated tracking video saved inside
      each per-subfolder result directory.
    track_grid_subfolder: Name of the per-subfolder folder that stores
      track-grid PNGs grouped by collapsed category and class.
  """

  input_image_directory: str
  output_root_directory: str
  output_frame_subfolder: str
  output_video_filename: str
  track_grid_subfolder: str


@dataclasses.dataclass(frozen=True)
class DINOv3Config:
  """DINOv3 stage-2 grading classifier settings.

  Attributes:
    repo_dir: Local filesystem path to the cloned DINOv3 repository.
    checkpoint_path: Path to the fine-tuned grading classifier checkpoint.
    model_name: Torch Hub model entrypoint name (e.g. 'dinov3_vitl16').
    inference_image_size: Square input resolution in pixels (e.g. 256).
    classification_batch_size: Number of crops classified per forward pass.
    image_mean: RGB normalization means.
    image_std: RGB normalization standard deviations.
    precision: Inference precision for the ViT-L backbone ('autocast' keeps
      weights in fp32 and runs matmuls in fp16; 'fp32' runs full precision).
  """

  repo_dir: str
  checkpoint_path: str
  model_name: str
  inference_image_size: int
  classification_batch_size: int
  image_mean: tuple[float, float, float]
  image_std: tuple[float, float, float]
  precision: str = "autocast"


@dataclasses.dataclass(frozen=True)
class RFDETRConfig:
  """RF-DETR (CircularNet) stage-1 detector settings.

  Attributes:
    checkpoint_path: Path to the RF-DETR segmentation checkpoint.
    device: Torch device string (e.g. 'cuda' or 'cpu').
    predict_threshold: Minimum confidence score for RF-DETR proposals.
    model_class: Class name inside the `rfdetr` package.
    resolution: Square input resolution in pixels (e.g. 432).
    candidate_classes: Optional subset of CircularNet class names to retain.
      When None, all detections above `predict_threshold` are kept.
    merge_contained: Whether to merge smaller detections contained inside larger
      detections.
  """

  checkpoint_path: str
  device: str
  predict_threshold: float = 0.5
  model_class: str = "RFDETRSegPreview"
  resolution: int = 432
  candidate_classes: tuple[str, ...] | None = None
  merge_contained: bool = False


@dataclasses.dataclass(frozen=True)
class ModelsConfig:
  """Stage-1 detector and stage-2 classifier model configurations.

  Attributes:
    detector: Active stage-1 detector identifier ('rfdetr').
    rfdetr: Configuration for the RF-DETR stage-1 detector.
    dinov3: Configuration for the DINOv3 stage-2 grading classifier.
  """

  detector: str
  rfdetr: RFDETRConfig
  dinov3: DINOv3Config


@dataclasses.dataclass(frozen=True)
class PromptConfig:
  """Post-processing thresholds and crop extraction geometry.

  Attributes:
    confidence_threshold: Base detector confidence threshold.
    score_threshold: Post-filter confidence threshold before tracking.
    containment_threshold: Area containment ratio above which a smaller
      detection inside a larger detection is suppressed.
    max_short_side: Maximum short-side image dimension in pixels before
      detection.
    crop_size: Target `(height, width)` of extracted classifier crops.
    crop_buffer_pixels: Pixel padding added around each tight bounding box.
    merge_overlap_threshold: Containment ratio above which contained boxes are
      merged when `merge_contained` is enabled.
    containment_mode: How contained sub-detections are suppressed ('mask'
      intersects full-resolution masks; 'box' intersects bounding boxes; 'off'
      disables suppression).
  """

  confidence_threshold: float
  score_threshold: float
  containment_threshold: float
  max_short_side: int
  crop_size: tuple[int, int]
  crop_buffer_pixels: int
  merge_overlap_threshold: float = 0.7
  containment_mode: str = "mask"


@dataclasses.dataclass(frozen=True)
class DetectionConfig:
  """Frame-level detection and decoding configuration.

  Attributes:
    active_prompt: Key into `configs` selecting the active `PromptConfig`.
    image_file_extensions: Glob patterns for input frame files.
    configs: Mapping from preset name to `PromptConfig`.
    prefetch_workers: Number of background threads decoding and resizing
      upcoming frames (0 runs synchronously on the main thread).
    frame_stride: Process only every N-th captured frame (1 processes every
      frame).
  """

  active_prompt: str
  image_file_extensions: list[str]
  configs: dict[str, PromptConfig]
  prefetch_workers: int = 0
  frame_stride: int = 1


@dataclasses.dataclass(frozen=True)
class TrackingConfig:
  """ByteTrack settings, belt motion compensation, and crop sampling options.

  Attributes:
    bytetrack_minimum_iou_threshold: Minimum IoU for ByteTrack to link a
      detection to an existing track. Ignored when `enable` is False.
    bytetrack_minimum_consecutive_frames: Minimum frames a track must persist
      before ByteTrack emits it. Ignored when `enable` is False.
    enable: When True (default), ByteTrack links detections across frames. When
      False, tracking is bypassed and every detection receives a fresh ID.
    extraction_stride: Extract a crop every N-th frame a track is seen in.
    max_classified_per_track: Classify at most K crops per track, spread evenly
      across the middle half of the track in offline mode or across unclipped
      interior sightings in online mode (0 classifies all extracted crops).
    belt_motion_compensation: When True, estimates inter-frame belt displacement
      via phase correlation and shifts boxes into belt coordinates for tracking.
    crop_extraction: How classifier crops are cut ('full_frame', 'roi', or
      'lazy').
    release_finished_tracks: When True, prunes tracks that ByteTrack can no
      longer revive down to their selected crops (or evicts them after online
      classification) to bound peak RAM.
    online_classification: When True, classifies sampled crops progressively
      during tracking so live UI overlays and hardware-bracketed batch counters
      receive immediate verdicts.
    edge_margin_pixels: Minimum pixel distance from the frame boundary for a
      detection box to count as an unclipped interior sighting during online
      classification.
    online_sample_interval_frames: Minimum processed frames between consecutive
      interior crops classified for a track in online mode.
  """

  bytetrack_minimum_iou_threshold: float
  bytetrack_minimum_consecutive_frames: int
  enable: bool = True
  extraction_stride: int = 1
  max_classified_per_track: int = 0
  belt_motion_compensation: bool = False
  crop_extraction: str = "full_frame"
  release_finished_tracks: bool = True
  online_classification: bool = True
  edge_margin_pixels: int = 15
  online_sample_interval_frames: int = 3


@dataclasses.dataclass(frozen=True)
class VisualizationConfig:
  """Output rendering and diagnostic artifact settings.

  Attributes:
    save_frames: Whether to save annotated per-frame PNGs.
    save_video: Whether to write an annotated MP4 video per subfolder.
    save_track_grids: Whether to render composite PNG grids per tracked bottle.
    output_video_fps: Frame rate of the output MP4 video.
    show_confidence_in_labels: Whether to include confidence scores in frame
      annotations.
    background_blend_color_rgb: RGB tuple used as the neutral crop background.
    track_grid_columns_per_row: Maximum number of crop tiles per row in a track
      grid.
    track_grid_thumbnail_size_inches: Tile size in inches for track grids.
    track_grid_dpi: Dots per inch used when converting tile size to pixels.
    save_per_crop_predictions: Whether to write `per_crop_predictions.json`
      containing all per-crop ballots.
    save_classified_crops: Whether to save individual 256x256 classified crops
      to disk.
  """

  save_frames: bool
  save_video: bool
  save_track_grids: bool
  output_video_fps: int
  show_confidence_in_labels: bool
  background_blend_color_rgb: tuple[int, int, int]
  track_grid_columns_per_row: int
  track_grid_thumbnail_size_inches: int
  track_grid_dpi: int
  save_per_crop_predictions: bool = False
  save_classified_crops: bool = False


@dataclasses.dataclass(frozen=True)
class CollapsedCategoriesConfig:
  """Optional grouping of fine-grained classes into broader categories.

  When enabled, every class in the pipeline's `classes` list must be assigned
  to exactly one category.

  Attributes:
    enable: Whether collapsed-category reporting is active.
    mapping: Mapping from category name to the list of fine-grained class names
      assigned to that category. Empty when disabled.
  """

  enable: bool
  mapping: dict[str, list[str]] = dataclasses.field(default_factory=dict)

  def get_category_for_class(self, class_name: str) -> str | None:
    """Returns the category that contains `class_name`, or None if disabled.

    Args:
      class_name: Fine-grained class name to look up.

    Returns:
      The matching category name when enabled, or None when disabled.

    Raises:
      ConfigurationError: If enabled and `class_name` is not present in any
        category.
    """
    if not self.enable:
      return None
    for category_name, class_list in self.mapping.items():
      if class_name in class_list:
        return category_name
    raise ConfigurationError(
        f"Class '{class_name}' is not assigned to any collapsed category."
    )

  def resolve_grade_category(self, class_name: str) -> str:
    """Resolves `class_name` to a coarse category ('accepted' or 'rejected').

    Uses the configured mapping when `enable` is True, and falls back to
    the standard `grade1` ('accepted') / `grade3` ('rejected') suffix convention
    when `enable` is False so batch summary statistics are always available.

    Args:
      class_name: Fine-grained class name to resolve.

    Returns:
      Coarse category string (e.g. 'accepted' or 'rejected').
    """
    if self.enable:
      category = self.get_category_for_class(class_name)
      if category is not None:
        return category
    if class_name.endswith("grade1"):
      return "accepted"
    if class_name.endswith("grade3"):
      return "rejected"
    return "other"

  def get_category_names(self) -> list[str]:
    """Returns configured category names in declaration order."""
    if not self.enable:
      return []
    return list(self.mapping.keys())


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
  """Merges `update` into `base` in place, recursing on nested dictionaries."""
  for key, value in update.items():
    if isinstance(value, dict) and isinstance(base.get(key), dict):
      _deep_merge(base[key], value)
    else:
      base[key] = value
  return base


def _resolve_package_path(path_str: str, package_root: str) -> str:
  """Resolves `path_str` against `package_root` if missing in `os.getcwd()`."""
  if not path_str or os.path.isabs(path_str) or os.path.exists(path_str):
    return path_str
  candidate = os.path.join(package_root, path_str)
  if os.path.exists(candidate):
    return candidate
  return path_str


def _build_detector_choice(models_section: dict[str, Any]) -> str:
  """Validates `models.detector`, requiring `'rfdetr'`."""
  choice = str(models_section.get("detector", "rfdetr")).lower()
  if choice != "rfdetr":
    raise ConfigurationError(
        f"models.detector must be 'rfdetr', got {choice!r}"
    )
  if not models_section.get("rfdetr"):
    raise ConfigurationError(
        "models.detector is 'rfdetr' but no models.rfdetr section is present"
    )
  return choice


def _build_rfdetr_config(
    raw_section: dict[str, Any] | None, package_root: str
) -> RFDETRConfig:
  """Builds and validates `RFDETRConfig` from raw YAML."""
  if not raw_section:
    raise ConfigurationError("Missing required 'models.rfdetr' section.")
  section = dict(raw_section)
  classes = section.get("candidate_classes")
  section["candidate_classes"] = tuple(classes) if classes else None
  if "checkpoint_path" in section:
    section["checkpoint_path"] = _resolve_package_path(
        section["checkpoint_path"], package_root
    )
  return RFDETRConfig(**section)


def _build_collapsed_categories_config(
    raw_section: dict[str, Any] | None, classes: list[str]
) -> CollapsedCategoriesConfig:
  """Builds and validates `CollapsedCategoriesConfig` from raw YAML.

  Args:
    raw_section: The raw `collapsed_categories` dictionary from YAML, or None if
      omitted.
    classes: Full list of fine-grained class names from the configuration.

  Returns:
    A validated `CollapsedCategoriesConfig` instance.

  Raises:
    ConfigurationError: If validation fails when enabled.
  """
  if raw_section is None or not raw_section.get("enable", False):
    return CollapsedCategoriesConfig(enable=False, mapping={})

  raw_mapping = raw_section.get("mapping") or {}
  if not isinstance(raw_mapping, dict) or not raw_mapping:
    raise ConfigurationError(
        "collapsed_categories.enable is true but 'mapping' is empty or missing."
    )

  seen_classes: dict[str, str] = {}
  for category_name, class_list in raw_mapping.items():
    if not isinstance(class_list, list) or not class_list:
      raise ConfigurationError(
          f"Category '{category_name}' must map to a non-empty list of class"
          " names."
      )
    for class_name in class_list:
      if class_name not in classes:
        raise ConfigurationError(
            f"Class '{class_name}' in category '{category_name}' is not present"
            " in the top-level 'classes' list."
        )
      if class_name in seen_classes:
        raise ConfigurationError(
            f"Class '{class_name}' is assigned to both"
            f" '{seen_classes[class_name]}' and '{category_name}'."
        )
      seen_classes[class_name] = category_name

  unmapped_classes = [
      class_name for class_name in classes if class_name not in seen_classes
  ]
  if unmapped_classes:
    raise ConfigurationError(
        "The following classes are not assigned to any collapsed category:"
        f" {unmapped_classes}"
    )

  return CollapsedCategoriesConfig(enable=True, mapping=dict(raw_mapping))


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
  """Root configuration object representing the entire pipeline state.

  Attributes:
    paths: Filesystem paths configuration.
    models: Detector and classifier model configurations.
    classes: Ordered list of target class names.
    detection: Detection and frame-sampling configuration.
    tracking: Multi-object tracking and crop-sampling configuration.
    visualization: Output rendering configuration.
    collapsed_categories: Optional coarse category mapping configuration.
  """

  paths: PathsConfig
  models: ModelsConfig
  classes: list[str]
  detection: DetectionConfig
  tracking: TrackingConfig
  visualization: VisualizationConfig
  collapsed_categories: CollapsedCategoriesConfig

  @classmethod
  def from_yaml(
      cls,
      yaml_path: str,
      overlay_paths: tuple[str, ...] = (),
      overrides: dict[str, Any] | None = None,
  ) -> PipelineConfig:
    """Parses a YAML file and optional overlays into a `PipelineConfig`.

    Args:
      yaml_path: Path to the base YAML configuration file.
      overlay_paths: Optional sequence of overlay YAML files merged in order.
      overrides: Optional dictionary of in-memory overrides merged last.

    Returns:
      A validated `PipelineConfig` instance.

    Raises:
      ConfigurationError: If any file is missing or configuration validation
        fails.
    """
    try:
      with open(yaml_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    except FileNotFoundError as err:
      raise ConfigurationError(f"Config file not found: {yaml_path}") from err

    for overlay_path in overlay_paths:
      try:
        with open(overlay_path, "r", encoding="utf-8") as file:
          _deep_merge(data, yaml.safe_load(file) or {})
      except FileNotFoundError as err:
        raise ConfigurationError(
            f"Overlay file not found: {overlay_path}"
        ) from err
    if overrides:
      _deep_merge(data, overrides)

    config_dir = os.path.dirname(os.path.abspath(yaml_path))
    package_root = (
        os.path.dirname(config_dir)
        if os.path.basename(config_dir) == "configs"
        else config_dir
    )

    prompt_configs = {}
    for name, cfg in data["detection"]["configs"].items():
      cfg_copy = dict(cfg)
      if "crop_size" in cfg_copy:
        cfg_copy["crop_size"] = tuple(cfg_copy["crop_size"])
      prompt_configs[name] = PromptConfig(**cfg_copy)

    classes = data["classes"]
    collapsed_categories = _build_collapsed_categories_config(
        raw_section=data.get("collapsed_categories"),
        classes=classes,
    )
    detector_choice = _build_detector_choice(data["models"])
    dinov3_raw = dict(data["models"]["dinov3"])
    dinov3_raw["repo_dir"] = _resolve_package_path(
        dinov3_raw["repo_dir"], package_root
    )
    dinov3_raw["checkpoint_path"] = _resolve_package_path(
        dinov3_raw["checkpoint_path"], package_root
    )
    dinov3_raw["image_mean"] = tuple(dinov3_raw["image_mean"])
    dinov3_raw["image_std"] = tuple(dinov3_raw["image_std"])

    return cls(
        paths=PathsConfig(**data["paths"]),
        models=ModelsConfig(
            detector=detector_choice,
            rfdetr=_build_rfdetr_config(
                data["models"].get("rfdetr"), package_root
            ),
            dinov3=DINOv3Config(**dinov3_raw),
        ),
        classes=classes,
        detection=DetectionConfig(
            active_prompt=data["detection"]["active_prompt"],
            image_file_extensions=data["detection"]["image_file_extensions"],
            configs=prompt_configs,
            prefetch_workers=data["detection"].get("prefetch_workers", 0),
            frame_stride=data["detection"].get("frame_stride", 1),
        ),
        tracking=TrackingConfig(**data["tracking"]),
        visualization=VisualizationConfig(**{
            **data["visualization"],
            "background_blend_color_rgb": tuple(
                data["visualization"]["background_blend_color_rgb"]
            ),
        }),
        collapsed_categories=collapsed_categories,
    )
