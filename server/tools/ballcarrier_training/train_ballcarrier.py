"""
Fine-tune a YOLO ball-carrier detector on Kaggle or Google Colab.

The dataset was auto-labeled from gameplay footage via the blue control-indicator
ring (class 0 = ball_carrier), with a few empty-label frames as hard negatives to
suppress the false positives the previous model had (tagging receivers/linemen).

--------------------------------------------------------------------------------
COLAB
--------------------------------------------------------------------------------
1. Upload `bc_dataset.zip` (via the Files pane, or mount Drive).
2. Run:
       !pip -q install ultralytics
       !unzip -q bc_dataset.zip -d /content
       !python train_ballcarrier.py --data /content/bc_dataset/data.yaml
   (Colab: Runtime > Change runtime type > GPU.)

--------------------------------------------------------------------------------
KAGGLE
--------------------------------------------------------------------------------
1. Create a Kaggle Dataset from `bc_dataset.zip` (Add Data > New Dataset).
   It mounts read-only at /kaggle/input/<slug>/bc_dataset/.
2. In a GPU notebook (Settings > Accelerator > GPU T4):
       !pip -q install ultralytics
       !python train_ballcarrier.py \
           --data /kaggle/input/<slug>/bc_dataset/data.yaml \
           --project /kaggle/working/runs
   Because /kaggle/input is read-only, always pass --project to a writable dir.

Outputs: best.pt under <project>/ballcarrier/weights/ — download and drop into
server/models/ as best_ballCarrier_detection.pt.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--weights", default="yolo11m.pt",
                    help="init weights (yolo11m.pt, or the current best_ballCarrier_detection.pt to continue)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="ballcarrier")
    args = ap.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=25,            # early-stop if val mAP plateaus
        # augmentation — help generalize from a single video's footage
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=0.0, translate=0.1, scale=0.5, fliplr=0.5,
        mosaic=1.0, close_mosaic=10,
        single_cls=True,
    )
    metrics = model.val(data=args.data, imgsz=args.imgsz)
    print("val metrics:", metrics.results_dict if hasattr(metrics, "results_dict") else metrics)
    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\nBEST WEIGHTS -> {best}\n"
          f"Download it and replace server/models/best_ballCarrier_detection.pt")


if __name__ == "__main__":
    main()
