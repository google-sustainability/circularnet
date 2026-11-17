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

"""Per-image exposure, contrast, color, and sharpness statistics for captures.

Usage:
  python code/image_quality.py --pair NEW_DIR:OLD_DIR [--pair ...] --out OUT_DIR
  [--every 5]
"""

from __future__ import annotations

import argparse
from concurrent import futures
import csv
import glob
import os
from typing import TypedDict

import cv2
import numpy as np


class ImageStats(TypedDict):
  """Per-image exposure, contrast, color, and sharpness metrics."""

  file: str
  w: int
  h: int
  kb: float
  mean: float
  p1: float
  p50: float
  p99: float
  range: float
  rms: float
  clip_hi: float
  clip_lo: float
  sat: float
  r_g: float
  b_g: float
  a: float
  bb: float
  sharp: float


KEYS = (
    "mean",
    "p1",
    "p50",
    "p99",
    "range",
    "rms",
    "clip_hi",
    "clip_lo",
    "sat",
    "r_g",
    "b_g",
    "a",
    "bb",
    "sharp",
    "kb",
)


def stats(path: str) -> ImageStats | None:
  """Computes exposure, color, and sharpness metrics for an image file.

  Args:
    path: Filesystem path to the image file to analyze.

  Returns:
    An `ImageStats` dictionary containing dimensions, file size, luminance
    percentiles, highlight/shadow clipping percentages, HSV/Lab color balance,
    and Laplacian sharpness, or None if OpenCV cannot decode `path`.
  """
  img = cv2.imread(path)
  if img is None:
    return None
  height, width = img.shape[:2]
  small = cv2.resize(
      img, (960, int(960 * height / width)), interpolation=cv2.INTER_AREA
  )
  gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
  hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
  lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
  p1, p50, p99 = np.percentile(gray, [1, 50, 99])
  blue_mean, green_mean, red_mean = [
      float(small[..., idx].astype(np.float32).mean()) for idx in range(3)
  ]
  return {
      "file": os.path.basename(path),
      "w": int(width),
      "h": int(height),
      "kb": float(os.path.getsize(path) / 1024.0),
      "mean": float(gray.mean()),
      "p1": float(p1),
      "p50": float(p50),
      "p99": float(p99),
      "range": float(p99 - p1),
      "rms": float(gray.std()),
      "clip_hi": float((gray >= 250).mean() * 100.0),
      "clip_lo": float((gray <= 5).mean() * 100.0),
      "sat": float(hsv[..., 1].mean()),
      "r_g": float(red_mean / max(green_mean, 1e-6)),
      "b_g": float(blue_mean / max(green_mean, 1e-6)),
      "a": float(lab[..., 1].mean() - 128.0),
      "bb": float(lab[..., 2].mean() - 128.0),
      "sharp": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
  }


def main() -> None:
  """Runs per-image quality comparison across paired capture directories."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--pair", action="append", required=True)
  parser.add_argument("--out", required=True)
  parser.add_argument("--every", type=int, default=5)
  args = parser.parse_args()

  rows: list[dict[str, str | int | float]] = []
  with futures.ProcessPoolExecutor(8) as executor:
    for pair in args.pair:
      pair_name = os.path.basename(pair.split(":")[0].rstrip("/"))
      for tag, directory in zip(("new", "old"), pair.split(":")):
        files = sorted(glob.glob(os.path.join(directory, "*.jp*g")))[
            :: args.every
        ]
        for stat_row in executor.map(stats, files, chunksize=8):
          if stat_row is not None:
            rows.append({
                **stat_row,
                "set": tag,
                "folder": os.path.basename(directory.rstrip("/")),
                "pair": pair_name,
            })

  os.makedirs(args.out, exist_ok=True)
  csv_path = os.path.join(args.out, "per_image.csv")
  with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

  header_cols = " ".join(f"{key:>7s}" for key in KEYS)
  print(f"{'pair':34s} {'set':3s} {'n':>4s} {'res':>9s} {header_cols}")
  for pair in args.pair:
    pair_name = os.path.basename(pair.split(":")[0].rstrip("/"))
    for tag in ("new", "old"):
      matching_rows = [
          row for row in rows if row["pair"] == pair_name and row["set"] == tag
      ]
      resolution_str = f"{matching_rows[0]['w']}x{matching_rows[0]['h']}"
      medians_str = " ".join(
          f"{np.median([row[key] for row in matching_rows]):7.2f}"
          for key in KEYS
      )
      print(
          f"{pair_name:34s} {tag:3s} {len(matching_rows):4d}"
          f" {resolution_str:>9s} {medians_str}"
      )


if __name__ == "__main__":
  main()
