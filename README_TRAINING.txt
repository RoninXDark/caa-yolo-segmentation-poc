CAA YOLO Segmentation Dataset
=============================

Generated from CVAT COCO file: instances_default.json
Images: 47
Annotations: 112
Split: train=38, val=9

Classes / YOLO IDs:
0: car flipped
1: open door
2: car defect
3: no car
4: car detected

How to train locally:
1) Open terminal in this folder.
2) Create/activate a Python environment.
3) Install dependencies:
   pip install ultralytics
4) Run:
   python train_yolo_seg.py

CPU-friendly first run:
   python train_yolo_seg.py --epochs 5 --imgsz 640 --batch 2 --device cpu

Longer local run:
   python train_yolo_seg.py --epochs 30 --imgsz 640 --batch 2 --device cpu

If you install CUDA PyTorch and have an NVIDIA GPU:
   python train_yolo_seg.py --epochs 60 --imgsz 960 --batch 4 --device 0

Notes:
- This dataset is tiny, so the result is only a toy check / overfit test.
- The class "no car" is annotated as a full-image polygon because the assessment asked for it. For a real detector/segmenter, no-car images are usually negative images with no object annotation.
- This project currently uses CPU-friendly defaults because the local PyTorch install is CPU-only.
- After training, check runs_caa/caa_seg/weights/best.pt and runs_caa/predictions_val/ for visual predictions.
