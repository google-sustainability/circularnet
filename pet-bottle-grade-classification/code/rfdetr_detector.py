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

"""RF-DETR (CircularNet) stage-1 instance segmentation detector."""

from __future__ import annotations

import collections
from typing import Any

import config_loader
import numpy as np
from PIL import Image
import supervision
import torch

_STATE_ARRAY_KEYS = ("masks", "masks_logits", "boxes", "scores")

# CircularNet class order, from the checkpoint's args['class_names'].
CIRCULARNET_CLASSES = (
    "Aluminium_Can",
    "Aluminium_Foil",
    "Battery",
    "Brush",
    "Bulb",
    "Fiber_Cardboard",
    "Fiber_Cup-&-glass",
    "Fiber_Paper",
    "Footwear",
    "Glass_Bottle",
    "Lighter",
    "Metals",
    "Metals_Bottle",
    "Metals_Container",
    "Metals_Lid",
    "Plastics-ABS_Electronics",
    "Plastics-HDPE_Bottle",
    "Plastics-HDPE_Container",
    "Plastics-HDPE_Lid",
    "Plastics-HDPE_Toys",
    "Plastics-HDPE_Tube",
    "Plastics-LDPE_Flexibles",
    "Plastics-MLP_Flexibles",
    "Plastics-MLP_Tube",
    "Plastics-PC_CD",
    "Plastics-PC_Goggles",
    "Plastics-PET_Blister-pack",
    "Plastics-PET_Bottle",
    "Plastics-PET_Container",
    "Plastics-PET_Cup-&-glass",
    "Plastics-PP",
    "Plastics-PP_Comb",
    "Plastics-PP_Container",
    "Plastics-PP_Cup-&-glass",
    "Plastics-PP_Pen",
    "Plastics-PP_Spoon",
    "Plastics-PP_Straw",
    "Plastics-PP_Tray",
    "Plastics-PS",
    "Plastics-PS_Container",
    "Plastics-PS_Cup-&-glass",
    "Plastics-PS_Flexibles",
    "Plastics-PS_Hangers",
    "Plastics-PVC_Flexibles",
    "Plastics-PVC_Pipe",
    "Plastics-Tetrapak_Carton",
    "Textile_Clothes",
    "Textile_Flexibles",
    "Tire",
    "Wood",
)


def group_contained_boxes(
    boxes_xyxy: np.ndarray, merge_overlap_threshold: float
) -> list[list[int]]:
  """Groups detection indices when smaller boxes lie inside larger boxes.

  Resolves transitive absorptions (e.g. box A inside B and B inside C) so all
  absorbed detections merge into the root enclosing detection.

  Args:
    boxes_xyxy: Array of shape `(N, 4)` in `[x_min, y_min, x_max, y_max]` order.
    merge_overlap_threshold: Containment ratio above which the smaller box is
      merged into the larger box.

  Returns:
    List of index groups, one list of member indices per surviving root box.
  """
  boxes = np.asarray(boxes_xyxy, dtype=np.float32)
  num_detections = len(boxes)
  if num_detections == 0:
    return []

  widths = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
  heights = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
  box_areas = widths * heights

  is_absorbed = [False] * num_detections
  absorb_target = list(range(num_detections))

  for idx_a in range(num_detections):
    if is_absorbed[idx_a]:
      continue
    for idx_b in range(idx_a + 1, num_detections):
      if is_absorbed[idx_b]:
        continue

      inter_w = max(
          0.0,
          float(min(boxes[idx_a, 2], boxes[idx_b, 2]))
          - float(max(boxes[idx_a, 0], boxes[idx_b, 0])),
      )
      inter_h = max(
          0.0,
          float(min(boxes[idx_a, 3], boxes[idx_b, 3]))
          - float(max(boxes[idx_a, 1], boxes[idx_b, 1])),
      )
      intersection_area = inter_w * inter_h

      smaller_index, larger_index, smaller_area = (
          (idx_a, idx_b, float(box_areas[idx_a]))
          if box_areas[idx_a] <= box_areas[idx_b]
          else (idx_b, idx_a, float(box_areas[idx_b]))
      )

      if smaller_area == 0.0:
        is_absorbed[smaller_index] = True
        if smaller_index == idx_a:
          break
        continue

      if (intersection_area / smaller_area) > merge_overlap_threshold:
        is_absorbed[smaller_index] = True
        absorb_target[smaller_index] = larger_index
        if smaller_index == idx_a:
          break

  groups: dict[int, list[int]] = {}
  for idx in range(num_detections):
    target = idx
    while is_absorbed[target] and absorb_target[target] != target:
      target = absorb_target[target]
    groups.setdefault(target, []).append(idx)
  return list(groups.values())


class RFDETRDetector:
  """Stage-1 detector backed by RF-DETR instance segmentation.

  Attributes:
    last_class_counts: Mapping from CircularNet class name to raw detection
      count from the most recent `detect()` call.
  """

  def __init__(
      self,
      checkpoint_path: str,
      device: str,
      prompt_config: config_loader.PromptConfig,
      predict_threshold: float = 0.5,
      candidate_classes: tuple[str, ...] | None = None,
      model_class: str = "RFDETRSegPreview",
      resolution: int = 432,
      merge_contained: bool = True,
  ) -> None:
    """Initializes the RF-DETR segmentation model and post-processing settings.

    Args:
      checkpoint_path: Path to the pretrained RF-DETR checkpoint file.
      device: Target device string (e.g. 'cuda' or 'cpu').
      prompt_config: Post-processing thresholds and containment settings.
      predict_threshold: Minimum confidence score for raw RF-DETR predictions.
      candidate_classes: Optional subset of `CIRCULARNET_CLASSES` to retain.
        When None, detections of all classes above `predict_threshold` are kept.
      model_class: RF-DETR class name inside the `rfdetr` module.
      resolution: Input square resolution for RF-DETR inference.
      merge_contained: Whether to merge smaller detections contained within
        larger detections.

    Raises:
      ValueError: If `candidate_classes` contains unknown class names.
    """
    import rfdetr

    self._device = torch.device(device if torch.cuda.is_available() else "cpu")
    self._config = prompt_config
    self._predict_threshold = predict_threshold
    self._merge_contained = merge_contained
    self.last_class_counts: dict[str, int] = {}

    # Full-resolution masks are needed on the GPU only by the mask-intersection
    # containment filter and by contained-box merging. Otherwise keep them on
    # CPU to avoid an unnecessary host->GPU->host round trip.
    masks_needed_on_gpu = (
        prompt_config.containment_mode == "mask" or merge_contained
    )
    self._mask_device = (
        self._device if masks_needed_on_gpu else torch.device("cpu")
    )
    self._model = getattr(rfdetr, model_class)(
        pretrain_weights=checkpoint_path,
        num_classes=len(CIRCULARNET_CLASSES),
        resolution=resolution,
    )
    if candidate_classes is None:
      self._keep_class_ids: set[int] | None = None
    else:
      unknown = set(candidate_classes) - set(CIRCULARNET_CLASSES)
      if unknown:
        raise ValueError(
            f"candidate_classes not in CircularNet taxonomy: {sorted(unknown)}"
        )
      self._keep_class_ids = {
          CIRCULARNET_CLASSES.index(name) for name in candidate_classes
      }

  def class_name(self, class_id: int) -> str:
    """Returns the human-readable CircularNet class name for `class_id`."""
    return CIRCULARNET_CLASSES[int(class_id)]

  def detect(self, image: Image.Image, prompt: str = "") -> dict[str, Any]:
    """Runs RF-DETR inference and post-processing on a single PIL image.

    Args:
      image: Input RGB PIL image.
      prompt: Unused preset identifier accepted for caller compatibility.

    Returns:
      A state dictionary containing CPU tensors for `masks`, `masks_logits`,
      `boxes`, and `scores`, plus `original_height` and `original_width`.
    """
    del prompt  # Unused by RF-DETR; class filtering uses candidate_classes.
    detections = self._model.predict(image, threshold=self._predict_threshold)
    state = self._to_state(detections, image)
    self.last_class_counts = state.pop("_class_counts")

    if state["scores"].shape[0] == 0:
      return self._move_state_to_cpu(state)

    mode = self._config.containment_mode
    if mode == "mask":
      state = self._filter_contained_sub_masks(state)
    elif mode == "box":
      state = self._filter_contained_boxes(state)
    if self._merge_contained:
      state = self._merge_contained_boxes(state)
    return self._move_state_to_cpu(state)

  def to_supervision_detections(
      self, state: dict[str, Any]
  ) -> supervision.Detections:
    """Converts a detector state dict into `supervision.Detections`."""
    boxes = state["boxes"].numpy().astype(np.float32)
    scores = state["scores"].numpy().astype(np.float32)

    if boxes.ndim == 1:
      boxes = boxes.reshape(0, 4)

    keep_mask = scores >= self._config.score_threshold
    kept_boxes = boxes[keep_mask]
    kept_scores = scores[keep_mask]

    if kept_boxes.shape[0] == 0:
      return supervision.Detections.empty()

    return supervision.Detections(
        xyxy=kept_boxes,
        confidence=kept_scores,
        class_id=np.zeros(len(kept_boxes), dtype=int),
    )

  def _move_state_to_cpu(
      self, inference_state: dict[str, Any]
  ) -> dict[str, Any]:
    """Moves all nested tensors in `inference_state` to CPU memory."""
    for key, value in inference_state.items():
      if isinstance(value, torch.Tensor):
        inference_state[key] = value.cpu()
      elif isinstance(value, dict):
        self._move_state_to_cpu(value)
    return inference_state

  def _filter_contained_sub_masks(
      self, state: dict[str, Any]
  ) -> dict[str, Any]:
    """Removes smaller masks largely contained within bigger masks."""
    masks = state["masks"]
    num_masks = masks.shape[0]
    if num_masks == 0:
      return state

    flat_masks = masks.view(num_masks, -1).float()
    pairwise_intersection = flat_masks @ flat_masks.T

    indices_to_remove: set[int] = set()
    for idx_a in range(num_masks):
      if idx_a in indices_to_remove:
        continue
      for idx_b in range(idx_a + 1, num_masks):
        if idx_b in indices_to_remove:
          continue

        area_a = pairwise_intersection[idx_a, idx_a].item()
        area_b = pairwise_intersection[idx_b, idx_b].item()
        smaller_index, smaller_area = (
            (idx_a, area_a) if area_a <= area_b else (idx_b, area_b)
        )

        if smaller_area == 0:
          indices_to_remove.add(smaller_index)
          continue

        intersection = pairwise_intersection[idx_a, idx_b].item()
        if (intersection / smaller_area) > self._config.containment_threshold:
          indices_to_remove.add(smaller_index)

    keep_tensor = torch.tensor(
        sorted(set(range(num_masks)) - indices_to_remove),
        dtype=torch.long,
        device=masks.device,
    )

    for key in _STATE_ARRAY_KEYS:
      state[key] = state[key][keep_tensor.to(state[key].device)]

    return state

  def _filter_contained_boxes(self, state: dict[str, Any]) -> dict[str, Any]:
    """Vectorized bounding-box containment filter."""
    boxes = state["boxes"]
    num_boxes = boxes.shape[0]
    if num_boxes < 2:
      return state

    areas = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (
        boxes[:, 3] - boxes[:, 1]
    ).clamp(min=0)
    inter_x1 = torch.maximum(boxes[:, None, 0], boxes[None, :, 0])
    inter_y1 = torch.maximum(boxes[:, None, 1], boxes[None, :, 1])
    inter_x2 = torch.minimum(boxes[:, None, 2], boxes[None, :, 2])
    inter_y2 = torch.minimum(boxes[:, None, 3], boxes[None, :, 3])
    intersection = (inter_x2 - inter_x1).clamp(min=0) * (
        inter_y2 - inter_y1
    ).clamp(min=0)

    smaller_area = torch.minimum(areas[:, None], areas[None, :])
    contained = intersection > smaller_area * self._config.containment_threshold
    contained &= torch.triu(torch.ones_like(contained), diagonal=1).bool()

    row_is_smaller = areas[:, None] <= areas[None, :]
    drop_mask = torch.zeros(num_boxes, dtype=torch.bool, device=boxes.device)
    drop_mask |= (contained & row_is_smaller).any(dim=1)
    drop_mask |= (contained & ~row_is_smaller).any(dim=0)
    drop_mask |= areas == 0

    if not bool(drop_mask.any()):
      return state
    keep_indices = (~drop_mask).nonzero(as_tuple=True)[0]
    for key in _STATE_ARRAY_KEYS:
      if state[key].shape[0] == num_boxes:
        state[key] = state[key][keep_indices.to(state[key].device)]
    return state

  def _merge_contained_boxes(self, state: dict[str, Any]) -> dict[str, Any]:
    """Merges detections where a smaller box lies inside a larger box."""
    masks = state["masks"]
    boxes = state["boxes"]
    scores = state["scores"]
    if len(scores) == 0:
      return state

    groups = group_contained_boxes(
        boxes.detach().cpu().numpy(), self._config.merge_overlap_threshold
    )

    merged_masks = []
    merged_boxes = []
    merged_scores = []
    for member_indices in groups:
      member_tensor = torch.tensor(
          member_indices, dtype=torch.long, device=boxes.device
      )
      merged_masks.append(
          masks[member_tensor.to(masks.device)].squeeze(1).any(dim=0)
      )
      group_boxes = boxes[member_tensor]
      merged_boxes.append(
          torch.stack([
              group_boxes[:, 0].min(),
              group_boxes[:, 1].min(),
              group_boxes[:, 2].max(),
              group_boxes[:, 3].max(),
          ])
      )
      merged_scores.append(
          torch.tensor(
              min(scores[member_tensor].sum().item(), 1.0),
              device=scores.device,
          )
      )

    state["masks"] = torch.stack(merged_masks).unsqueeze(1)
    state["boxes"] = torch.stack(merged_boxes)
    state["scores"] = torch.stack(merged_scores)
    return state

  def _to_state(
      self, detections: supervision.Detections, image: Image.Image
  ) -> dict[str, Any]:
    """Adapts `supervision.Detections` into the pipeline tensor state dict."""
    width, height = image.size

    if len(detections) == 0 or detections.mask is None:
      empty_mask = torch.zeros(
          (0, 1, height, width), dtype=torch.bool, device=self._mask_device
      )
      return {
          "masks": empty_mask,
          "masks_logits": torch.zeros(
              0, dtype=torch.float32, device=self._device
          ),
          "boxes": torch.zeros(
              (0, 4), dtype=torch.float32, device=self._device
          ),
          "scores": torch.zeros((0,), dtype=torch.float32, device=self._device),
          "_class_counts": {},
          "original_height": height,
          "original_width": width,
      }

    if self._keep_class_ids is None:
      keep = np.ones(len(detections), dtype=bool)
    else:
      keep = np.array(
          [
              int(cls_id) in self._keep_class_ids
              for cls_id in detections.class_id
          ],
          dtype=bool,
      )

    raw_masks = detections.mask if keep.all() else detections.mask[keep]
    masks = (
        torch.from_numpy(
            np.ascontiguousarray(raw_masks.astype(bool, copy=False))
        )
        .unsqueeze(1)
        .to(self._mask_device)
    )
    boxes = (
        torch.from_numpy(np.ascontiguousarray(detections.xyxy[keep]))
        .float()
        .to(self._device)
    )
    scores = (
        torch.from_numpy(np.ascontiguousarray(detections.confidence[keep]))
        .float()
        .to(self._device)
    )
    class_counts = collections.Counter(
        CIRCULARNET_CLASSES[int(cls_id)] for cls_id in detections.class_id[keep]
    )

    return {
        "masks": masks,
        "masks_logits": torch.zeros(
            masks.shape[0], dtype=torch.float32, device=self._device
        ),
        "boxes": boxes,
        "scores": scores,
        "_class_counts": dict(class_counts),
        "original_height": height,
        "original_width": width,
    }
