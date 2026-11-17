# PET Bottle Grade Classification Pipeline

Takes camera frames of a conveyor belt and gives every bottle that passes an
**accept** (food-grade, `grade1`) or **reject** (`grade3`) verdict. Validated
across multiple material recovery facilities on an NVIDIA T4 GPU. This package
is the starting point for edge deployment and further iteration.

## 1. Repository Layout

| Path                    | Contents                                          |
| :---------------------- | :------------------------------------------------ |
| `code/`                 | Pipeline (`main.py` and modules), `calibrate.py`, |
:                         : and `image_quality.py`.                           :
| `configs/pipeline.yaml` | Base configuration shared across deployments.     |
:                         : Site-specific differences go in calibration       :
:                         : overlays. Paths are relative to the               :
:                         : `pet-bottle-grade-classification/` directory.     :
| `models/`               | Local directory where the RF-DETR detector and    |
:                         : DINOv3 grading classifier checkpoints are         :
:                         : downloaded (Section 2).                           :
| `tests/`                | Unit tests for configuration loading, calibration |
:                         : rules, crop selection, and track-level voting     :
:                         : (`test_pipeline.py`).                             :
| `requirements.txt`      | Package versions validated on the reference       |
:                         : development environment.                          :

Run every command below from the `pet-bottle-grade-classification/` directory.

## 2. Setup

1.  **Install Python dependencies** (Python 3.10+, CUDA GPU recommended for full
    inference): On a bare Ubuntu image, OpenCV first needs:

    ```bash
    sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0
    ```

    Then install the Python packages:

    ```bash
    pip install -r requirements.txt
    ```

    *Note for NVIDIA Jetson (aarch64):* Install `torch` and `torchvision` from
    NVIDIA's JetPack wheels for the device's JetPack version instead of the
    pinned versions in `requirements.txt`; keep the other packages at the pinned
    versions where possible.

2.  **Clone the DINOv3 backbone repository**: The classifier uses Meta's DINOv3
    repository via `torch.hub.load(..., source="local")` to build the ViT-L/16
    architecture:

    ```bash
    git clone https://github.com/facebookresearch/dinov3.git code/dinov3
    ```

3.  **Download the model checkpoints into `models/`**:

    | File in `models/`                  | Description  | Size | Public GCS Endpoint                                                                                                                                             |
    | :--------------------------------- | :----------- | :--- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- |
    | `rfdetr_checkpoint_best_total.pth` | RF-DETR      | 136  | `https://storage.googleapis.com/tf_model_garden/vision/waste_identification_ml/CN-ModelCheckpoints/July2026_checkpoint/checkpoint_best_total.pth`               |
    :                                    : segmentation : MB   :                                                                                                                                                                 :
    :                                    : detector     :      :                                                                                                                                                                 :
    :                                    : (CircularNet :      :                                                                                                                                                                 :
    :                                    : 50-class     :      :                                                                                                                                                                 :
    :                                    : waste        :      :                                                                                                                                                                 :
    :                                    : checkpoint)  :      :                                                                                                                                                                 :
    | `dinov3_grading_6sep2026.pth`      | DINOv3       | 1.2  | `https://storage.googleapis.com/tf_model_garden/vision/waste_identification_ml/CN-ModelCheckpoints/pet_bottle_grade_classification/dinov3_grading_6sep2026.pth` |
    :                                    : ViT-L/16     : GB   :                                                                                                                                                                 :
    :                                    : grading      :      :                                                                                                                                                                 :
    :                                    : classifier   :      :                                                                                                                                                                 :
    :                                    : (21 PET      :      :                                                                                                                                                                 :
    :                                    : bottle       :      :                                                                                                                                                                 :
    :                                    : classes)     :      :                                                                                                                                                                 :

    ```bash
    mkdir -p models
    wget -O models/rfdetr_checkpoint_best_total.pth \
      https://storage.googleapis.com/tf_model_garden/vision/waste_identification_ml/CN-ModelCheckpoints/July2026_checkpoint/checkpoint_best_total.pth
    wget -O models/dinov3_grading_6sep2026.pth \
      https://storage.googleapis.com/tf_model_garden/vision/waste_identification_ml/CN-ModelCheckpoints/pet_bottle_grade_classification/dinov3_grading_6sep2026.pth
    ```

4.  **Licenses**: `code/dinov3` and the classifier's backbone weights fall under
    Meta's DINOv3 License (`code/dinov3/LICENSE.md`). Ensure it covers your
    intended deployment.

## 3. Verification & Smoke Test

### Unit Tests (CPU, no model checkpoints required)

To verify your Python environment, configuration validation, calibration rules,
crop extraction, and track-level voting logic without downloading GPU
checkpoints:

```bash
python -m unittest discover -s tests -v
```

### End-to-End GPU Smoke Test

If you have downloaded the smoke-test frame sessions into `smoke_test/frames/`:

```bash
python code/main.py --config configs/pipeline.yaml --input-dir smoke_test/frames --output-dir smoke_test/output
```

Expected on an NVIDIA T4 (~1 min 23 s including model load, peak RAM 3.7 GB).
Each folder is one sorted batch:

| Folder                           | Bottles tracked | Verdict                 |
| :------------------------------- | :-------------- | :---------------------- |
| `cat19_dirt_jars` (dirty jars,   | 65              | 65 rejected, 0 accepted |
: should be rejected)              :                 :                         :
| `cat08_clean_pet_water_no_label` | 83              | 70 accepted, 13         |
: (clean, should be accepted)      :                 : rejected (green-belt    :
:                                  :                 : tint; see Section 8,    :
:                                  :                 : Item 4)                 :

Counts are printed at the end of each folder's log
(`smoke_test/output/<folder>/pipeline.log`, under `"Total tracked objects"` and
`"By class"`). A different GPU architecture can shift a bottle or two through
floating-point differences; larger differences indicate a setup issue.

## 4. Running on a Deployment Site

**Input:** A directory whose immediate subfolders each hold one session of
consecutive frames, named `img_YYYYMMDD_HHMMSS_mmm.jpg` so they sort in
chronological order. Each subfolder is tracked independently.

```bash
python code/main.py --config configs/pipeline.yaml --overlay calib/<site>/calibration_overlay.yaml \
    --input-dir /data/frames --output-dir /data/results
```

**Output** (per subfolder in the output directory):

-   `pipeline.log`: Progress logs followed by a summary with total tracked
    bottles and per-class counts.
-   `per_crop_predictions.json` (when
    `visualization.save_per_crop_predictions: true`): Each bottle's final
    resolved class, the predicted class and confidence for each classified crop,
    frame filenames, and all 21 class probabilities.
-   `track_grids_by_category/` (when `visualization.save_track_grids: true`):
    One composite image per tracked bottle showing its extracted crops and
    per-crop predictions. Useful for visual review; adds ~7% runtime overhead,
    so disabled by default.
-   `classified_crops/` (when `visualization.save_classified_crops: true`): The
    exact 256x256 blended crops fed to the classifier.

**Verdict:** Classes ending in `grade1` are **accept** (food-grade PET); classes
ending in `grade3` are **reject**. The full 21-class taxonomy is defined in
`configs/pipeline.yaml`.

## 5. How It Works

| Stage          | What happens            | Key settings                      |
| :------------- | :---------------------- | :-------------------------------- |
| Frame sampling | Processes every N-th    | `detection.frame_stride` (set by  |
:                : captured frame. Bottles : calibration)                      :
:                : remain in view for 6–15 :                                   :
:                : s, so skipping frames   :                                   :
:                : still observes each     :                                   :
:                : bottle multiple times.  :                                   :
| Detection      | RF-DETR instance        | `models.rfdetr.predict_threshold: |
:                : segmentation at 432 px  : 0.3`, `containment_mode\: box`    :
:                : input on frames resized :                                   :
:                : to 1024 px short side.  :                                   :
:                : Bounding boxes 98%      :                                   :
:                : contained inside a      :                                   :
:                : larger box are          :                                   :
:                : suppressed.             :                                   :
| Tracking       | ByteTrack multi-object  | `bytetrack_minimum_iou_threshold: |
:                : tracking. Optional      : 0.1`, `belt_motion_compensation`  :
:                : phase-correlation belt  : (set by calibration)              :
:                : motion compensation     :                                   :
:                : tracks in belt          :                                   :
:                : coordinates for         :                                   :
:                : fast-moving belts.      :                                   :
| Crops          | Each sighting is cut    | `crop_extraction: roi`            |
:                : out using its instance  :                                   :
:                : mask (with interior     :                                   :
:                : holes flood-filled),    :                                   :
:                : edges softened, and     :                                   :
:                : composited onto a       :                                   :
:                : neutral 256x256         :                                   :
:                : ImageNet-mean           :                                   :
:                : background.             :                                   :
| Crop selection | Classifies the first    | `online_classification: true`,    |
:                : confirmed sighting      : `max_classified_per_track\: 3`,   :
:                : immediately for live UI : `edge_margin_pixels\: 15`,        :
:                : feedback. If the first  : `online_sample_interval_frames\:  :
:                : crop touches the frame  : 3`                                :
:                : border (`< 15 px`), it  :                                   :
:                : is marked provisional   :                                   :
:                : and superseded by up to :                                   :
:                : 3 unclipped interior    :                                   :
:                : crops spaced by 3       :                                   :
:                : processed frames.       :                                   :
| Classification | DINOv3 ViT-L/16         | `models.dinov3.*`                 |
:                : classifier using        :                                   :
:                : mixed-precision         :                                   :
:                : (`autocast`) matrix     :                                   :
:                : math in per-frame or    :                                   :
:                : 32-crop batches.        :                                   :
| Verdict        | Majority vote across    | `collapsed_categories.enable:     |
:                : the bottle's selected   : true`                             :
:                : crops; ties broken by   :                                   :
:                : summed confidence,      :                                   :
:                : collapsed to `accepted` :                                   :
:                : (`grade1`) vs           :                                   :
:                : `rejected` (`grade3`).  :                                   :

### Settings Tested and Rejected (Leave at Defaults)

-   **Detection threshold 0.2:** Loses bottles (64 -> 50 on dirty jars) because
    low-confidence boxes spanning multiple adjacent bottles cause the
    containment filter to suppress the true individual bottle detections inside
    them.
-   **Downscaling frames below 1024 px:** Reduced fine-grained grade accuracy
    from 50% to 29% on a benchmark batch.
-   **Full fp16 classifier weights (`precision: half`):** Overflows ViT-L
    weights and produces `NaN` logits. Keep `precision: autocast` (default).
-   **Software exposure/gamma correction:** Improved clean-bottle recall on
    overexposed frames, but reduced dirty-bottle rejection accuracy (95.8% ->
    93.1% rejected). Fix exposure on the camera hardware instead.

## 6. Per-Camera Calibration

The optimal `frame_stride` and `belt_motion_compensation` depend on belt speed,
bottle density, and camera frame rate. Run `calibrate.py` per camera:

-   At initial installation, and
-   After any change to the camera, mounting height/angle, capture frame rate,
    or conveyor belt speed.

### Calibration Procedure

1.  **Record** 2–3 minutes of consecutive frames from the camera at the
    production frame rate during normal belt operation (not an artificial
    single-class batch).
2.  **Run calibration** on the target deployment device:

    ```bash
    python code/calibrate.py --images /data/calib_capture --config configs/pipeline.yaml \
        --out calib/<site> --memory-limit-gb <device RAM minus headroom>
    ```

    Running full calibration takes roughly 3x the capture duration plus one
    full-rate reference pipeline pass. Pass `--no-measure` to stop after rule
    evaluation (takes only a few minutes) for a quick initial assessment.
3.  **Inspect the output:** Read `calib/<site>/calibration_report.md` and
    inspect `calib/<site>/overlays/density_*.jpg` to verify that each visible
    bottle receives a single bounding box.
4.  **Apply the overlay:** Pass
    `--overlay calib/<site>/calibration_overlay.yaml` to `code/main.py` (Section
    4).

### Calibration Steps & Gates

| Step                  | Measurement              | Rule or Gate              |
| :-------------------- | :----------------------- | :------------------------ |
| Capture interval      | Extracted from filename  | Sets the real-time        |
:                       : timestamps (or `--fps`)  : latency budget per        :
:                       :                          : captured frame            :
| Exposure check        | Belt black level (Lab L, | WARN if black level > 55  |
:                       : 1st percentile) and HSV  : or mean saturation < 40   :
:                       : saturation               :                           :
| Characterisation      | Runs detector + tracker  | WARN if > 25% of boxes    |
:                       : on every frame\:         : heavily overlap (piled    :
:                       : density, track lengths,  : material)                 :
:                       : belt speed, crowding     :                           :
| Frame-skip tolerance  | Fraction of a track's    | Largest stride `k` with   |
:                       : box pairs `k` frames     : <= 2% of pairs below the  :
:                       : apart that still overlap : IoU threshold             :
:                       : above the tracker IoU    :                           :
:                       : threshold                :                           :
| Belt compensation     | Compares lag IoU in      | Enabled only if belt      |
:                       : image vs. belt           : coordinates permit a      :
:                       : coordinates              : larger stride than image  :
:                       :                          : coordinates and belt      :
:                       :                          : speed >= 2 px/frame       :
| Track length bound    | Median complete track    | Stride <= `median_length  |
:                       : length                   : / 6`, ensuring at least 6 :
:                       :                          : sightings so 3 crops can  :
:                       :                          : be spread across the      :
:                       :                          : middle half               :
| On-device measurement | Runs the full pipeline   | Must stay within time     |
:                       : at stride 1 (reference), : budget, retain >= 95% of  :
:                       : the proposed stride, and : reference tracks, keep    :
:                       : the next smaller         : reject share within 2     :
:                       : candidate stride         : percentage points of      :
:                       :                          : reference, and stay under :
:                       :                          : `--memory-limit-gb`       :

### Example Calibration Profiles (NVIDIA T4, 450 frames)

| Deployment        | Proposed Stride | Belt Compensation | Warnings    |
: Profile           :                 :                   :             :
| :---------------- | :-------------- | :---------------- | :---------- |
| Site A (5 fps,    | 5               | on                | none        |
: fast belt, ~55    :                 :                   :             :
: detections/frame) :                 :                   :             :
| Site B (10 fps,   | 8               | off               | washed out  |
: overexposed       :                 :                   :             :
: camera)           :                 :                   :             :
| Site C (10 fps,   | 8               | off               | washed out, |
: piled multi-layer :                 :                   : crowded     :
: material)         :                 :                   :             :
| Site C (10 fps,   | 8               | on                | none        |
: normal            :                 :                   :             :
: single-layer      :                 :                   :             :
: mixed production) :                 :                   :             :

## 7. Benchmark Results (NVIDIA T4)

Accept/reject accuracy across single-category sorted validation batches:

| Validation Dataset | Bottles | Clean     | Dirty Rejected  | Overall  |
:                    :         : Accepted  :                 : Accuracy :
| :----------------- | :------ | :-------- | :-------------- | :------- |
| Site B             | 420     | 340 / 348 | 67 / 72 (93.1%) | 96.9%    |
: (exposure-adjusted :         : (97.7%)   :                 :          :
: frames)            :         :           :                 :          :
| Site B (original   | 419     | 282 / 347 | 69 / 72 (95.8%) | 83.8%    |
: overexposed        :         : (81.3%)   :                 :          :
: frames)            :         :           :                 :          :
| Site C (original   | 375     | 204 / 223 | 146 / 152       | 93.3%    |
: frames)            :         : (91.5%)   : (96.1%)         :          :

Latency on dense mixed production footage (30–34 detections/frame, every 4th
frame processed): 105–119 ms per captured frame on an NVIDIA T4, with peak RAM
of 6.75 GB when `release_finished_tracks: true` is enabled.

## 8. Considerations for Edge Deployment

1.  **Live UI & hardware-bracketed batch streaming:** `PETBottlePipeline`
    supports both folder-based batch processing (`pipeline.run()`) and
    low-latency single-frame streaming
    (`pipeline.process_frame(frame_bgr, annotate=True)`). With
    `tracking.online_classification: true` (default), each bottle is classified
    on its first confirmed sighting for immediate UI feedback, and refined with
    up to 3 unclipped interior crops as it crosses the belt. Use
    `pipeline.start_batch(batch_id)`, `pipeline.stop_batch()`, and
    `pipeline.get_batch_summary()` (or pass `batch_signal` / `batch_signal_fn`)
    to bracket `grade1` (accept) vs. `grade3` (reject) statistics from a
    hardware PLC/GPIO signal without restarting the camera stream or
    double-counting bottles across batch boundaries.
2.  **Edge hardware calibration:** Always run `calibrate.py` directly on the
    target edge device (e.g., Jetson AGX Orin) to account for differences in
    memory bandwidth and ARM CPU image decoding throughput.
3.  **Camera exposure:** Lock camera exposure and white balance manually.
    Overexposed frames reduce clean-bottle acceptance accuracy from ~95% to
    ~81%; the calibration exposure check automatically warns when this occurs.
4.  **Conveyor belt color:** Brightly colored (e.g., green) conveyor belts can
    show through transparent PET bottles, tinting clear water bottles
    yellow-green and causing a classifier trained without color augmentation to
    misclassify them as dirty. If deploying over a colored belt, include color
    augmentation or belt-matched samples when fine-tuning the classifier.
5.  **Non-PET material:** The 21-class grading head assumes detected objects are
    bottles/jars and maps non-PET items (e.g., milk pouches, cups, film
    fragments) to the nearest class (typically a `grade3` reject class).
    Accept/reject sorting remains valid, though fine-grained class breakdowns on
    un-pre-sorted mixed waste will include those items.
6.  **Piled material:** When material is piled multiple layers deep, instance
    segmentation only detects the top visible fraction. Keep conveyor feed
    single-layered; the calibration crowding check warns when box overlap
    exceeds 25%.
