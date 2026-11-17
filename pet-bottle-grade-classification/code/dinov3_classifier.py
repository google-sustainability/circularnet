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

"""DINOv3 classification module for batched crop inference."""

from __future__ import annotations

from collections.abc import Sequence
import pickle
from typing import Any

import config_loader
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as torch_functional
from torchvision.transforms import v2

POOLING_CLS = "cls"
POOLING_CLS_MEAN_PATCH = "cls_mean_patch"


class ClassifierError(Exception):
  """Exception raised for classifier loading or shape mismatch issues."""


class Dinov3ClassificationModule(nn.Module):
  """Underlying DINOv3 architecture mapping extracted features to logits."""

  def __init__(
      self, repo_dir: str, model_name: str, num_classes: int, pooling: str
  ) -> None:
    """Initializes the DINOv3 backbone and linear classification head.

    Args:
      repo_dir: Local filesystem path to the cloned DINOv3 repository.
      model_name: Torch Hub entrypoint name (e.g. 'dinov3_vitl16').
      num_classes: Number of output classes for the linear head.
      pooling: Feature pooling strategy (`POOLING_CLS` or
        `POOLING_CLS_MEAN_PATCH`).
    """
    super().__init__()
    self.pooling = pooling
    self.backbone_model = torch.hub.load(
        repo_dir, model_name, source="local", pretrained=False
    )

    hidden_size = self.backbone_model.norm.normalized_shape[0]
    head_input_features = (
        hidden_size if pooling == POOLING_CLS else 2 * hidden_size
    )

    self.head = nn.Linear(
        in_features=head_input_features, out_features=num_classes, bias=True
    )

  def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
    """Extracts pooled feature representations from the DINOv3 backbone."""
    if self.pooling == POOLING_CLS:
      return self.backbone_model(inputs)

    token_features = self.backbone_model.forward_features(inputs)
    return torch.cat(
        [
            token_features["x_norm_clstoken"],
            token_features["x_norm_patchtokens"].mean(dim=1),
        ],
        dim=1,
    )

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    """Computes unnormalized class logits for `inputs`."""
    return self.head(self.extract_features(inputs))


class DINOv3Classifier:
  """Provides batched predictions utilizing the configured DINOv3 model."""

  def __init__(
      self,
      config: config_loader.DINOv3Config,
      class_names: Sequence[str],
      device: str,
  ) -> None:
    """Initializes the classifier by auto-detecting pooling and loading weights.

    Args:
      config: DINOv3 model and preprocessing settings.
      class_names: Ordered sequence of target class names.
      device: Torch device string (e.g. 'cuda' or 'cpu').
    """
    self._device = torch.device(device if torch.cuda.is_available() else "cpu")
    self._class_names = list(class_names)
    self._config = config
    self._transform = v2.Compose([
        v2.ToImage(),
        v2.Resize(
            (config.inference_image_size, config.inference_image_size),
            antialias=True,
        ),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=config.image_mean, std=config.image_std),
    ])

    self._model = self._load_and_build_model()
    self._model.eval()

  def _load_and_build_model(self) -> Dinov3ClassificationModule:
    """Loads state dict and uses its head shape to infer pooling strategy."""
    try:
      checkpoint = torch.load(
          self._config.checkpoint_path,
          map_location=self._device,
          weights_only=True,
      )
    except pickle.UnpicklingError as err:
      raise ClassifierError(
          "Checkpoint contains non-tensor objects rejected by"
          " weights_only=True. Save tensor-only 'model_state_dict' weights or"
          " allowlist required benign types via"
          " torch.serialization.safe_globals."
      ) from err

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
      saved_state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "head.weight" in checkpoint:
      saved_state_dict = checkpoint
    else:
      raise ClassifierError(
          "Checkpoint missing required 'model_state_dict' or 'head.weight'."
      )
    if (
        not isinstance(saved_state_dict, dict)
        or "head.weight" not in saved_state_dict
    ):
      raise ClassifierError(
          "Checkpoint missing required 'model_state_dict' or 'head.weight'."
      )
    probe_backbone = torch.hub.load(
        self._config.repo_dir,
        self._config.model_name,
        source="local",
        pretrained=False,
    )

    hidden_size = probe_backbone.norm.normalized_shape[0]
    head_features = saved_state_dict["head.weight"].shape[1]

    if head_features == hidden_size:
      pooling = POOLING_CLS
    elif head_features == 2 * hidden_size:
      pooling = POOLING_CLS_MEAN_PATCH
    else:
      raise ClassifierError(
          f"Cannot infer pooling. Head dims {head_features} mismatch hidden"
          f" {hidden_size}"
      )

    model = Dinov3ClassificationModule(
        repo_dir=self._config.repo_dir,
        model_name=self._config.model_name,
        num_classes=len(self._class_names),
        pooling=pooling,
    ).to(self._device)

    model.load_state_dict(saved_state_dict)
    return model

  @torch.no_grad()
  def predict_batch(
      self, images: Sequence[Image.Image]
  ) -> list[dict[str, Any]]:
    """Classifies a batch of PIL images in a single forward pass.

    Args:
      images: Sequence of RGB PIL images to classify.

    Returns:
      A list of prediction dictionaries (one per input image) containing
      `predicted_class`, `predicted_probability` (0-100 scale), and
      `all_probabilities`.
    """
    if not images:
      return []

    tensors = [self._transform(img) for img in images]
    batch_tensor = torch.stack(tensors).to(self._device)

    if self._config.precision == "autocast":
      # Weights stay fp32; only matmuls run in fp16. Softmax is computed outside
      # the autocast region in fp32 for numerical stability.
      with torch.autocast(self._device.type, dtype=torch.float16):
        logits = self._model(batch_tensor)
    else:
      logits = self._model(batch_tensor)

    probabilities = (
        torch_functional.softmax(logits.float(), dim=1).cpu().numpy()
    )

    predictions = []
    for prob_row in probabilities:
      idx = int(np.argmax(prob_row))
      predictions.append({
          "predicted_class": self._class_names[idx],
          "predicted_probability": float(prob_row[idx] * 100.0),
          "all_probabilities": {
              cls_name: float(prob * 100.0)
              for cls_name, prob in zip(self._class_names, prob_row)
          },
      })
    return predictions
