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

"""Wrapper around `supervision.ByteTrack` with minimum-IoU threshold semantics."""

from __future__ import annotations

import supervision as sv


class ByteTrackTracker:
  """Adapts `supervision.ByteTrack` to accept a minimum IoU threshold."""

  def __init__(
      self,
      minimum_iou_threshold: float = 0.8,
      minimum_consecutive_frames: int = 1,
  ) -> None:
    """Initializes the ByteTrack instance.

    Args:
      minimum_iou_threshold: Minimum IoU required for ByteTrack to associate a
        detection with an existing track.
      minimum_consecutive_frames: Number of consecutive frames a track must be
        observed before being confirmed.
    """
    # supervision.ByteTrack interprets minimum_matching_threshold as a fused
    # cost bound: cost = 1 - IoU * score. Converting minimum_iou_threshold via
    # 1.0 - minimum_iou_threshold provides the intended IoU lower bound.
    cost_threshold = 1.0 - minimum_iou_threshold
    self._tracker = sv.ByteTrack(
        minimum_matching_threshold=cost_threshold,
        minimum_consecutive_frames=minimum_consecutive_frames,
    )

  @property
  def max_time_lost(self) -> int:
    """Processed frames after which a lost track is permanently removed."""
    return int(self._tracker.max_time_lost)

  def update(self, detections: sv.Detections) -> sv.Detections:
    """Updates tracker state with the current frame's detections."""
    return self._tracker.update_with_detections(detections)

  def reset(self) -> None:
    """Resets internal tracker state and ID counters."""
    self._tracker.reset()
