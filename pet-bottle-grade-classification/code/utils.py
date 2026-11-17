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

"""General logging, image loading, and memory utilities for the pipeline."""

from __future__ import annotations

from collections.abc import Sequence
import gc
import logging
import os
import sys

import cv2
import numpy as np
from PIL import Image
import torch

_LOGGER_NAME = "pet_pipeline"


def get_logger() -> logging.Logger:
  """Returns a configured logger writing to stdout.

  The logger bypasses third-party root loggers (`propagate=False`) and is
  idempotent: repeated calls return the same instance with a single stream
  handler attached.

  Returns:
    The shared pipeline logger instance.
  """
  logger = logging.getLogger(_LOGGER_NAME)
  if logger.handlers:
    return logger
  logger.setLevel(logging.INFO)
  handler = logging.StreamHandler(stream=sys.stdout)
  handler.setFormatter(
      logging.Formatter(
          "[%(asctime)s] %(levelname)s %(message)s",
          datefmt="%Y-%m-%d %H:%M:%S",
      )
  )
  logger.addHandler(handler)
  logger.propagate = False
  return logger


def attach_file_handler(log_file_path: str) -> logging.FileHandler:
  """Attaches a file handler to the pipeline logger for per-subfolder logging.

  The new handler inherits the current logger level and reuses the formatter
  of the existing stream handler so file logs match console logs.

  Args:
    log_file_path: Path where the log file will be written.

  Returns:
    The attached `FileHandler` so the caller can detach it later.
  """
  logger = get_logger()
  file_handler = logging.FileHandler(log_file_path, mode="w", encoding="utf-8")
  file_handler.setLevel(logger.level)

  if logger.handlers:
    existing_formatter = logger.handlers[0].formatter
    if existing_formatter is not None:
      file_handler.setFormatter(existing_formatter)

  logger.addHandler(file_handler)
  return file_handler


def detach_file_handler(file_handler: logging.FileHandler) -> None:
  """Removes a file handler from the pipeline logger and closes it.

  Args:
    file_handler: The handler previously returned by `attach_file_handler`.
  """
  logger = get_logger()
  logger.removeHandler(file_handler)
  file_handler.close()


def prepare_frame(
    frame_or_path: str | np.ndarray | Image.Image,
    max_short_side: int,
    input_is_bgr: bool = True,
) -> tuple[Image.Image, np.ndarray]:
  """Loads/accepts a frame and downscales it, returning `(pil_rgb, rgb_array)`.

  Accepts a file path (`str`), an in-memory OpenCV/camera `np.ndarray`, or a
  `PIL.Image.Image`. Returning both the `PIL.Image` and the underlying RGB
  `np.ndarray` avoids redundant full-frame array copies between the detector,
  `TrackManager`, and `PipelineVisualizer`.

  Args:
    frame_or_path: Path to an image file on disk, a 3-channel `np.ndarray`, or a
      `PIL.Image.Image`.
    max_short_side: Maximum allowed length of the shortest side; larger frames
      are downscaled preserving aspect ratio using Lanczos interpolation.
    input_is_bgr: When `frame_or_path` is an `np.ndarray`, indicates whether its
      channel order is BGR (OpenCV default) rather than RGB.

  Returns:
    A tuple `(pil_image_rgb, rgb_uint8_array)`.

  Raises:
    FileNotFoundError: If `frame_or_path` is a path that cannot be read.
    TypeError: If `frame_or_path` is not a supported type.
  """
  if isinstance(frame_or_path, str):
    bgr_img = cv2.imread(frame_or_path)
    if bgr_img is None:
      raise FileNotFoundError(
          f"OpenCV could not read the image: {frame_or_path}"
      )
    height, width = bgr_img.shape[:2]
    short_side = min(width, height)
    if short_side > max_short_side:
      scale = max_short_side / short_side
      new_width = int(width * scale)
      new_height = int(height * scale)
      bgr_resized = cv2.resize(
          bgr_img, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4
      )
    else:
      bgr_resized = bgr_img
    rgb_array = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_array), rgb_array

  if isinstance(frame_or_path, np.ndarray):
    arr = frame_or_path
    height, width = arr.shape[:2]
    short_side = min(width, height)
    if short_side > max_short_side:
      scale = max_short_side / short_side
      new_width = int(width * scale)
      new_height = int(height * scale)
      arr = cv2.resize(
          arr, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4
      )
    rgb_array = (
        cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        if input_is_bgr
        else np.ascontiguousarray(arr)
    )
    return Image.fromarray(rgb_array), rgb_array

  if isinstance(frame_or_path, Image.Image):
    pil_img = frame_or_path.convert("RGB")
    width, height = pil_img.size
    short_side = min(width, height)
    if short_side > max_short_side:
      rgb_in = np.asarray(pil_img)
      scale = max_short_side / short_side
      new_width = int(width * scale)
      new_height = int(height * scale)
      rgb_array = cv2.resize(
          rgb_in, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4
      )
      return Image.fromarray(rgb_array), rgb_array
    rgb_array = np.asarray(pil_img)
    return pil_img, rgb_array

  raise TypeError(
      f"Unsupported frame input type: {type(frame_or_path).__name__}"
  )


def load_and_resize_image(img_path: str, max_short_side: int) -> Image.Image:
  """Loads an image via OpenCV and downscales it using Lanczos interpolation.

  Args:
    img_path: Path to the image file on disk.
    max_short_side: Maximum allowed length of the shortest side; if the image is
      larger, it is downscaled preserving aspect ratio.

  Returns:
    The loaded and (optionally) resized image as a PIL RGB Image.

  Raises:
    FileNotFoundError: If OpenCV is unable to read the file.
  """
  pil_image, _ = prepare_frame(img_path, max_short_side)
  return pil_image


def ensure_directories_exist(directories: Sequence[str]) -> None:
  """Creates each directory in `directories` if it does not already exist.

  Args:
    directories: Sequence of directory paths to create. Empty strings are
      skipped.
  """
  for directory in directories:
    if directory:
      os.makedirs(directory, exist_ok=True)


def flush_memory() -> None:
  """Forces Python garbage collection and clears the PyTorch CUDA cache."""
  gc.collect()
  if torch.cuda.is_available():
    torch.cuda.empty_cache()
