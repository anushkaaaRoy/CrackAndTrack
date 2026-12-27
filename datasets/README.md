# RDD2022 India data setup

## Keep data out of Git

Do not place the raw dataset, prepared images/labels, generated splits, model checkpoints, or training runs in the repository. Store them in a local data folder or a shared Google Drive folder. The root `.gitignore` excludes common dataset folders and training artifacts; the directory exception in this folder exists only so this guide can be versioned.

The repository contains the preparation, training, and evaluation scripts under `scripts/`. Dataset paths are arguments/configuration, not fixed to a contributor's drive letter.

## Get the dataset

Use the project team's shared Google Drive folder for the agreed RDD2022 India archive:

1. Ask the project owner to share the folder with your Google account with at least Viewer access.
2. Open the shared Drive link and confirm you can see the RDD2022 India archive. If the owner provides a shortcut, add it to **My Drive**; otherwise download the archive or use Google Drive for desktop to make the folder available locally.
3. Extract the archive outside the Git checkout. Preserve its `India` directory structure and original filenames.
4. Confirm these locations exist:
   - `India\train\images`
   - `India\train\annotations\xmls`
   - `India\test\images`
5. Do not upload the dataset to a public repository. Check the shared folder's access and the dataset licence before redistributing it.

The shared Drive link is intentionally not embedded in this repository; the project owner controls access and should provide it to collaborators.

## Attribution and licence

Attribute the dataset to the **RDD2022 Road Damage Detector project**: <https://github.com/sekilab/RoadDamageDetector>. The dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence: <https://creativecommons.org/licenses/by/4.0/>. Retain attribution and any notices supplied with the archive when sharing derived materials, and check the source project for any updated terms or dataset-specific notices.

CrackAndTrack's initial task uses only the RDD2022 **D40** category, mapped to class `0: pothole`. Other damage classes are excluded from the generated YOLO labels.

## Existing verified prepared split

The verified prepared folder is separate from this repository. Configure its location per machine:

```powershell
$env:RDD2022_ROOT = Read-Host "Path to the folder containing the India directory"
$env:RDD2022_INDIA_ROOT = Join-Path $env:RDD2022_ROOT "India"
$env:RDD2022_PREPARED = Join-Path $env:RDD2022_INDIA_ROOT "prepared_yolov8n_v2"
```

For this verified split, the expected counts are:

| Data | Count |
| --- | ---: |
| Annotated source training images | 7,706 |
| Valid D40 pothole boxes | 3,187 |
| Train images | 5,394 |
| Validation images | 1,541 |
| Held-out annotated test images | 771 |
| Official unannotated test images (separate) | 1,959 |

Do **not** rerun preparation over the verified folder or regenerate its splits just to start training. On a GPU runtime (the project setup machine is CPU-only), the primary experiment trains YOLO26s from its `data_colab.yaml`:

```powershell
python scripts\train_model.py `
  --data "$env:RDD2022_PREPARED\data_colab.yaml" `
  --model yolo26s.pt --epochs 100 --batch 8 --imgsz 640 --device 0 --seed 42
```

To train the YOLOv8n comparison baseline on the exact same unchanged split, use the same command with `--model yolov8n.pt` and a distinct `--name` (for example `rdd2022_yolov8n`). Keep both run directories and checkpoints outside Git. Choose the batch size for the actual GPU; reduce it to 4 or 2 if memory is insufficient. `scripts\train_model.py` defaults to CUDA when available and CPU otherwise, but training on CPU is not recommended for this dataset.

The preparation script refuses to use an output directory that already exists. If you intentionally need to create a fresh, independent copy from the raw annotated source, choose a new output folder:

```powershell
$env:RDD2022_NEW_OUTPUT = Join-Path $env:RDD2022_INDIA_ROOT "prepared_yolov8n_seed42_new"
python scripts\prepare_dataset.py `
  --images "$env:RDD2022_INDIA_ROOT\train\images" `
  --annotations "$env:RDD2022_INDIA_ROOT\train\annotations\xmls" `
  --official-test-images "$env:RDD2022_INDIA_ROOT\test\images" `
  --output "$env:RDD2022_NEW_OUTPUT" `
  --seed 42
```

This creates a seeded 70/20/10 split using only annotated training images. Missing XML annotations are excluded (not assumed negative); complete empty XML annotations are valid negative images. The official unannotated test images remain separate, and are never the held-out metric test set. Inspect the generated `dataset_summary.json`, label checks, and visual samples before training.

## Google Colab GPU workflow

1. Ask the project owner for the shared Drive folder containing the prepared verified folder. Add the shared folder to **My Drive** or copy the prepared folder into your Drive. Keep `images/`, `labels/`, and `data_colab.yaml` together.
2. In Colab, select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Clone the repository using your team's GitHub URL, then mount Drive:

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
!git clone https://github.com/<OWNER>/<REPOSITORY>.git
%cd <REPOSITORY>
!pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
!pip install "ultralytics==8.4.262" "PyYAML==6.0.2" "opencv-python==4.11.0.86"
```

The notebook checks the installed Ultralytics, PyTorch, PyYAML, and OpenCV versions, confirms CUDA is available, and loads the YOLO26s pretrained checkpoint before training. It does not replace Colab's CUDA-enabled PyTorch installation.

4. Set the path to the prepared folder as it appears in your Drive. The portable YAML resolves `images/train`, `images/val`, and `images/test` relative to its own directory:

```python
import os
os.environ["RDD2022_PREPARED"] = "/content/drive/MyDrive/<shared-folder>/prepared_yolov8n_v2"
os.environ["RDD2022_RESULTS"] = "/content/drive/MyDrive/CrackAndTrack_Results"
```

5. The local Windows machine used during project setup is CPU-only; do the model training in Colab (or another GPU host). The primary experiment is YOLO26s. Ultralytics downloads the selected pretrained initialization when the training command is run.

```bash
!python scripts/train_model.py \
  --data "$RDD2022_PREPARED/data_colab.yaml" \
  --model yolo26s.pt --epochs 100 --batch 8 --imgsz 640 \
  --device 0 --seed 42 --project "$RDD2022_RESULTS" --name rdd2022_yolo26s
```

To run the matched YOLOv8n baseline, repeat with `--model yolov8n.pt --name rdd2022_yolov8n`. For a ready-to-run mount, guard, training, evaluation, and comparison walkthrough, open [the Colab notebook](../notebooks/CrackAndTrack_RDD2022_Colab_Training.ipynb).

### Resume an interrupted run

Use the existing run's `weights/last.pt` checkpoint. Ultralytics restores the saved training arguments and output directory; the script validates that optimizer state is present and refuses to silently start a fresh run if the checkpoint is not resumable. Do not pass fresh-run hyperparameters with `--resume`.

```bash
!python scripts/train_model.py \
  --resume "$RDD2022_RESULTS/rdd2022_yolo26s/weights/last.pt"
```

For YOLOv8n, use the corresponding `rdd2022_yolov8n/weights/last.pt`. Resuming reuses that checkpoint's saved run directory; a separate fresh run receives a new incremented directory rather than overwriting earlier results.

6. Evaluate each trained checkpoint on the **held-out annotated test split** (`images/test` in `data_colab.yaml`), not the unannotated official test folder. The evaluator also reports a documented small-pothole diagnostic (ground-truth box area at most 1% of the image, IoU 0.5, confidence 0.25 by default). Predictions matched to valid larger potholes are ignored for small-object false positives. Reports also include Ultralytics stage timing, timed predict-call/FPS, file size, and GPU memory when available:

```bash
!python scripts/evaluate_model.py \
  --weights "$RDD2022_RESULTS/rdd2022_yolo26s/weights/best.pt" \
  --data "$RDD2022_PREPARED/data_colab.yaml" --split test \
  --model-name YOLO26s \
  --output "$RDD2022_RESULTS/yolo26s_test_evaluation.json"
```

7. Compare the JSON reports only after both runs use the same dataset config, split, confidence threshold, and IoU threshold:

```bash
!python scripts/evaluate_model.py \
  --weights "$RDD2022_RESULTS/rdd2022_yolov8n/weights/best.pt" \
  --data "$RDD2022_PREPARED/data_colab.yaml" --split test \
  --model-name YOLOv8n \
  --output "$RDD2022_RESULTS/yolov8n_test_evaluation.json"
!python scripts/compare_models.py \
  "$RDD2022_RESULTS/yolo26s_test_evaluation.json" \
  "$RDD2022_RESULTS/yolov8n_test_evaluation.json" \
  --model-names YOLO26s YOLOv8n \
  --output "$RDD2022_RESULTS/model_comparison.csv"
```

Keep results and model checkpoints in Drive so they survive the Colab runtime ending. Never commit the dataset, `best.pt`/`last.pt`, or run output to Git. Results are not benchmark claims until the commands have completed; the held-out test is for final evaluation and must not be used to tune training or thresholds.
