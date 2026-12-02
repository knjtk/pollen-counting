#!/usr/bin/env python3
"""
infer_yolo_detect.py -- รันโมเดล YOLO (Baseline หรือ Super Res, train ด้วย
train_yolo_detect.py) นับ viable/non_viable ต่อภาพ เขียน counts.csv schema เดียวกับ
สคริปต์ eval อื่นทั้งหมด (image,viable,non_viable,total) ให้ evaluate_retrained_models.py
เอาไปเทียบกันได้ตรง ๆ

    python infer_yolo_detect.py --weights "...\\model_baseline\\baseline\\weights\\best.pt" ^
        --img-dir "C:\\pullen_work\\claude_pullen\\bbox_data\\yolo\\images\\val" ^
        --out "C:\\pullen_work\\claude_pullen\\eval_baseline" --conf 0.25 --iou 0.7 --imgsz 256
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
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_dets import (load_image_ids, box_records,  # noqa: E402
                        write as write_dets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", default="./yolo_eval")
    ap.add_argument("--coco-gt", default="",
                     help="COCO ground-truth json for THIS split. Supplying it "
                          "writes dets.json for AP evaluation; image ids come "
                          "from it, never from directory order.")

    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--max-det", type=int, default=300,
                     help="Ultralytics' own default is 300 and every existing "
                          "result was produced without passing it, so 300 here "
                          "reproduces them exactly. Raise it only when NMS is "
                          "deliberately loosened, where 300 would silently clip "
                          "the raw detection set and the clipping would look "
                          "like a property of the model.")
    ap.add_argument("--tta", action="store_true",
                     help="Ultralytics built-in test-time augmentation (augment=True). "
                          "Given to YOLO so the TTA comparison is like for like.")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    names = model.names  # {0:'viable', 1:'non_viable'} ถ้าเทรนด้วย export_bbox_dataset.py

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(a.img_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"ไม่พบภาพใน {a.img_dir}")

    rows = []
    all_dets, missing_ids, img_ids = [], [], None
    if a.coco_gt:
        img_ids = load_image_ids(a.coco_gt)
        print(f"COCO detections enabled; {len(img_ids)} image ids from {a.coco_gt}")
    for f in files:
        res = model.predict(source=str(f), conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                            max_det=a.max_det, augment=a.tta, verbose=False)[0]
        n_v = n_nv = 0
        if res.boxes is not None:
            for cls_id in res.boxes.cls.cpu().tolist():
                label = names[int(cls_id)]
                if label == "viable":
                    n_v += 1
                elif label == "non_viable":
                    n_nv += 1
        rows.append({"image": f.stem, "viable": n_v, "non_viable": n_nv, "total": n_v + n_nv})
        if img_ids is not None:
            iid = img_ids.get(f.stem)
            if iid is None:
                missing_ids.append(f.stem)
            elif res.boxes is not None and len(res.boxes):
                # map through names, not through the raw index: the COCO
                # category order and YOLO's class order need not agree
                cids = [1 if names[int(c)] == "viable" else 2
                        for c in res.boxes.cls.cpu().tolist()]
                all_dets.extend(box_records(iid, res.boxes.xyxy.cpu().numpy(), cids,
                                             res.boxes.conf.cpu().tolist()))
        print(f"{f.name:<32} viable={n_v:>4} non_viable={n_nv:>4}")

    if img_ids is not None:
        if missing_ids:
            raise SystemExit(f"{len(missing_ids)} images have no COCO id, e.g. "
                             f"{missing_ids[:3]} -- wrong --coco-gt for this split?")
        write_dets(all_dets, out / "dets.json")

    with open(out / "counts.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "viable", "non_viable", "total"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nบันทึก {out / 'counts.csv'}")


if __name__ == "__main__":
    main()
