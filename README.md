# CAA YOLOv8 Segmentation Proof of Concept

YOLOv8 segmentation proof of concept for checking whether a small custom dataset can separate several car/scene states from manually annotated images.

The dataset was labeled manually in CVAT with polygon masks, exported from CVAT as COCO, converted into YOLO segmentation format, and trained locally with Ultralytics YOLOv8. This repository is designed as a portfolio-ready snapshot of the experiment: dataset structure, training script, metrics, and visual predictions are all visible from GitHub.

> Important: this is a feasibility check, not a production-grade model. The dataset is intentionally small, so better prediction quality requires a larger and more varied dataset with more examples per class, lighting condition, camera angle, and edge case.

## Visual Results

### Training Curves

![YOLO training curves](docs/assets/training-results.png)

### Validation: Labels vs Predictions

| Ground truth labels | Model predictions |
| --- | --- |
| ![Validation labels](docs/assets/validation-labels.jpg) | ![Validation predictions](docs/assets/validation-predictions.jpg) |

### Prediction Samples

| Sample 1 | Sample 2 |
| --- | --- |
| ![Prediction sample station 1](docs/assets/sample-prediction-station-1.jpg) | ![Prediction sample station 2](docs/assets/sample-prediction-station-2.jpg) |

### Confusion Matrix

| Confusion matrix | Normalized confusion matrix |
| --- | --- |
| ![Confusion matrix](docs/assets/confusion-matrix.png) | ![Normalized confusion matrix](docs/assets/confusion-matrix-normalized.png) |

## Dataset Summary

| Item | Value |
| --- | ---: |
| Total images | 47 |
| Train images | 38 |
| Validation images | 9 |
| YOLO label files | 47 |
| Polygon annotations | 112 |
| Classes | 5 |

## Classes

| YOLO ID | Class | Annotations |
| ---: | --- | ---: |
| 0 | car flipped | 12 |
| 1 | open door | 34 |
| 2 | car defect | 31 |
| 3 | no car | 6 |
| 4 | car detected | 29 |

## Training Summary

The included run is a short CPU-friendly training check. It is useful for validating the annotation pipeline and confirming that the model can start learning from the masks, but the metrics should not be interpreted as final production performance.

| Metric | Boxes | Masks |
| --- | ---: | ---: |
| Precision | 0.00651 | 0.00651 |
| Recall | 0.62857 | 0.62857 |
| mAP50 | 0.17898 | 0.17489 |
| mAP50-95 | 0.13057 | 0.13020 |

Full training log: [`reports/results.csv`](reports/results.csv)  
Training arguments: [`reports/training_args.yaml`](reports/training_args.yaml)

## What This Project Shows

- Manual polygon annotation workflow in CVAT.
- COCO-to-YOLO segmentation dataset preparation.
- YOLOv8 segmentation training with Ultralytics.
- Train/validation split for a small custom image dataset.
- Visual validation with label/prediction comparison images.
- Honest evaluation of a small-dataset proof of concept.

## Repository Layout

```text
.
|-- images/
|   |-- train/
|   `-- val/
|-- labels/
|   |-- train/
|   `-- val/
|-- source/
|   `-- instances_default.json
|-- docs/
|   `-- assets/
|-- reports/
|   |-- results.csv
|   `-- training_args.yaml
|-- data.yaml
|-- train_yolo_seg.py
|-- requirements.txt
`-- README.md
```

## Run Locally

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

Train a small CPU-friendly model:

```bash
python train_yolo_seg.py --epochs 5 --imgsz 640 --batch 2 --device cpu
```

Longer local run:

```bash
python train_yolo_seg.py --epochs 30 --imgsz 640 --batch 2 --device cpu
```

GPU run, if CUDA PyTorch is installed:

```bash
python train_yolo_seg.py --epochs 60 --imgsz 960 --batch 4 --device 0
```

## Notes and Limitations

- The dataset is small and class distribution is uneven, so the model needs more labeled examples for stable predictions.
- The `no car` class is represented as a full-image polygon because this was part of the assessment setup. In a production detector/segmenter, no-car cases are usually handled as negative images without object annotations.
- Model weights and raw training run folders are intentionally excluded from git. The repository keeps the dataset, training script, summarized reports, and visual result assets.
- Next improvement: collect more data, balance classes, add more lighting/camera conditions, and run a longer GPU training session.
