#!/usr/bin/env python3
"""
train_yolo_detect.py -- เทรน YOLO object detector (ultralytics) บน dataset ที่ได้จาก
export_bbox_dataset.py (Baseline) หรือ upscale_dataset.py (Super Res) -- สคริปต์เดียว
ใช้ได้ทั้งคู่ ต่างกันแค่ --data ชี้ dataset.yaml คนละตัว และ --imgsz

ค่า default (model=yolo11n.pt, imgsz=256) อิงจากชื่อ run เดิมที่เจอใน
grid_pullen_baseline.ipynb ของคุณ ("yolov11n_pullen_detect_baseline_256_2") --
ปรับ --imgsz/--epochs/--model ได้ตามต้องการถ้าค่าเดิมตั้งไว้อย่างอื่น

(Super Res ตัดออกจากการเทียบแล้ว -- สคริปต์นี้ใช้เทรน Baseline เท่านั้น)

ต้องรันบนเครื่องที่มี ultralytics + GPU (sandbox นี้ไม่มี GPU/ultralytics ติดตั้งไว้)

    python train_yolo_detect.py --data "C:\\pullen_work\\claude_pullen\\bbox_data\\yolo\\dataset.yaml" ^
        --project "C:\\pullen_work\\claude_pullen\\model_baseline" --name baseline ^
        --imgsz 256 --epochs 150 --model yolo11n.pt

หลังเทรนเสร็จ ได้ weights ที่ <project>/<name>/weights/best.pt -- เอาไปใช้กับ
infer_yolo_detect.py หรือ infer_sahi.py (SAHI ใช้ weights ตัวเดียวกันนี้) ต่อได้เลย
"""

import sys as _sys
try:
    # These files print Thai. A Windows console, and any redirected pipe, default
    # to cp1252, where the first Thai character raises UnicodeEncodeError and
    # kills the run -- sometimes after hours of training. Setting it here rather
    # than in the launcher means it cannot be forgotten by whoever starts the
    # script, and errors="replace" guarantees output can never be fatal.
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset.yaml")
    ap.add_argument("--project", required=True, help="โฟลเดอร์เก็บผลลัพธ์ -- แยกจากโมเดลอื่นเสมอ")
    ap.add_argument("--name", default="train")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights เริ่มต้น")
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=0)
    ap.add_argument("--patience", type=int, default=30, help="early-stop patience")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)
    # exist_ok=True is essential. With the default (False) Ultralytics silently
    # renames the output folder to <name>2, <name>3, ... if <name> already
    # exists -- which it does as soon as one run has failed. Every downstream
    # script then looks in <name>/weights/best.pt and finds nothing.
    results = model.train(
        data=a.data, project=a.project, name=a.name, exist_ok=True,
        imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
        device=a.device, patience=a.patience,
    )

    # report where the weights REALLY landed, not where we hoped they would
    save_dir = Path(getattr(results, "save_dir", Path(a.project) / a.name))
    best = save_dir / "weights" / "best.pt"
    print(f"\nเทรนเสร็จ -- save_dir: {save_dir}")
    print(f"best weights: {best}   exists={best.exists()}")
    if not best.exists():
        print("[ERROR] best.pt not found -- downstream inference will fail")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
