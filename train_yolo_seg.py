from ultralytics import YOLO
import argparse

# Small segmentation model. Good for testing/overfitting this tiny dataset.
# Install first: pip install ultralytics

def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLO segmentation model on the CAA dataset.")
    parser.add_argument("--model", default="yolov8n-seg.pt", help="Segmentation model weights to start from.")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=2, help="Batch size.")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers. 0 is safest on Windows/CPU.")
    parser.add_argument("--device", default="cpu", help="Use 'cpu' or GPU index like '0' if CUDA is installed.")
    parser.add_argument("--conf", type=float, default=0.25, help="Prediction confidence threshold.")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)
    model.train(
        data="data.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=10,
        device=args.device,
        project="runs_caa",
        name="caa_seg",
        task="segment",
    )

    # Validate after training
    model.val(data="data.yaml", imgsz=args.imgsz, task="segment", device=args.device)

    # Predict on validation images and save visual results
    model.predict(
        source="images/val",
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project="runs_caa",
        name="predictions_val",
    )

if __name__ == "__main__":
    main()
