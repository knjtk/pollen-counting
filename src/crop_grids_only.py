#!/usr/bin/env python3
"""
crop_grids_only.py -- crop กริดจากภาพดิบด้วย YOLO OBB (best_gird_model.pt) แล้ว save
ไม่มี StarDist / ไม่นับ / ไม่ classify -- ใช้เตรียมภาพให้ผู้ใช้ไปทำ annotation ต่อ

ต่างจาก grid_localize_yolo.py เดิม:
  - เดิม: crop -> รัน StarDist ต่อ -> เขียน counts.csv (เพื่อ pipeline นับ)
  - นี่: crop เท่านั้น -> save เป็น .jpg -> จบ (เพื่อ annotation)

Naming convention (สำคัญสำหรับ traceability):
  {source_stem}_g{k}.jpg          -- k = index ของกริดในภาพต้นทาง (ปกติเจอ 1 อัน = _g0)
  crops_manifest.csv              -- ต้นทาง <-> ปลายทาง + confidence + ขนาด
  missing_grid.csv                -- ภาพที่ YOLO ไม่เจอกริดเลย (ต้องเช็คด้วยตา)

    python crop_grids_only.py "C:\\pullen_work\\claude_pullen\\TEST_IMG" \\
        --grid-model "C:\\pullen_work\\all_process_defualtres\\best_gird_model.pt" \\
        --out "C:\\pullen_work\\claude_pullen\\TEST_IMG_crops" \\
        --grid-conf 0.3

หมายเหตุ: จะข้าม subfolder และไฟล์ที่ไม่ใช่ภาพ (xlsx, txt, ฯลฯ) อัตโนมัติ
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def crop_rotated_rect(image, pts):
    """warp กรอบเอียงให้ตั้งตรง -- copy จาก grid_localize_yolo.py เดิม (logic เดียวกัน)"""
    rect = cv2.minAreaRect(pts.astype(np.float32))
    box = cv2.boxPoints(rect).astype(int)
    width, height = int(rect[1][0]), int(rect[1][1])
    if width <= 0 or height <= 0:
        return None
    dst_pts = np.array([[0, height - 1], [0, 0], [width - 1, 0], [width - 1, height - 1]],
                        dtype="float32")
    M = cv2.getPerspectiveTransform(np.array(box, dtype="float32"), dst_pts)
    return cv2.warpPerspective(image, M, (width, height))


def detect_grid_crops(grid_model, img, conf=0.3):
    """คืน list ของ (crop_bgr, label, conf, wh) ทุกกริดที่เจอในภาพ"""
    results = grid_model.predict(source=img, conf=conf, verbose=False)
    out = []
    for result in results:
        obb = result.obb
        if obb is None or obb.xyxyxyxy is None or len(obb.xyxyxyxy) == 0:
            continue
        pts_all = obb.xyxyxyxy.cpu().numpy() if hasattr(obb.xyxyxyxy, "cpu") else obb.xyxyxyxy
        confs = obb.conf.cpu().numpy() if hasattr(obb.conf, "cpu") else obb.conf
        clss = obb.cls.cpu().numpy() if hasattr(obb.cls, "cpu") else obb.cls
        for i, box_points in enumerate(pts_all):
            pts = box_points.reshape(4, 2).astype(np.float32)
            crop = crop_rotated_rect(img, pts)
            if crop is None:
                continue
            label = result.names.get(int(clss[i]), "grid") if clss is not None else "grid"
            conf_v = float(confs[i]) if confs is not None else 0.0
            h, w = crop.shape[:2]
            out.append((crop, label, conf_v, (w, h)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img_dir", help="โฟลเดอร์ภาพดิบ (เช่น TEST_IMG)")
    ap.add_argument("--grid-model", required=True, help="path ของ best_gird_model.pt")
    ap.add_argument("--out", required=True, help="โฟลเดอร์ผลลัพธ์ (จะสร้างใหม่ถ้ายังไม่มี)")
    ap.add_argument("--grid-conf", type=float, default=0.3,
                     help="threshold ของ YOLO OBB (default 0.3)")
    ap.add_argument("--min-crop-size", type=int, default=200,
                     help="ข้าม crop ที่เล็กกว่านี้ (px) -- ปกติกริดจริง >= 500 px "
                          "อันเล็กมักเป็น false positive")
    ap.add_argument("--jpg-quality", type=int, default=95)
    ap.add_argument("--limit", type=int, default=0, help="ทดสอบกี่ภาพแรก (0=ทั้งหมด)")
    a = ap.parse_args()

    from ultralytics import YOLO

    src = Path(a.img_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    files = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if a.limit:
        files = files[:a.limit]
    if not files:
        sys.exit(f"ไม่พบภาพใน {src}")
    print(f"ภาพต้นทาง: {len(files)} ไฟล์  -> save crops ที่ {out}")

    print(f"โหลด YOLO grid model: {a.grid_model}")
    model = YOLO(a.grid_model)

    manifest = []
    missing = []
    n_crops = 0
    n_skipped_small = 0
    t0 = time.time()
    for i, f in enumerate(files, 1):
        img = cv2.imread(str(f))
        if img is None:
            missing.append({"source": f.name, "reason": "อ่านภาพไม่ได้"})
            continue
        crops = detect_grid_crops(model, img, a.grid_conf)
        if not crops:
            missing.append({"source": f.name, "reason": f"YOLO ไม่เจอกริด (conf>={a.grid_conf})"})
            print(f"  [{i:>4}/{len(files)}] {f.name}  -- ไม่เจอกริด")
            continue
        for k, (crop, label, conf, (w, h)) in enumerate(crops):
            if min(w, h) < a.min_crop_size:
                n_skipped_small += 1
                continue
            out_name = f"{f.stem}_g{k}.jpg"
            out_path = out / out_name
            cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, a.jpg_quality])
            manifest.append({
                "source": f.name, "crop": out_name, "grid_index": k,
                "grid_label": label, "grid_conf": round(conf, 3),
                "crop_w": w, "crop_h": h,
            })
            n_crops += 1
        elapsed = time.time() - t0
        eta = elapsed / i * (len(files) - i)
        if i % 20 == 0 or i == len(files):
            print(f"  [{i:>4}/{len(files)}] {f.name}  crops={n_crops}  "
                  f"({elapsed:.0f}s, ETA {eta:.0f}s)")

    # ---- manifest + missing report
    if manifest:
        with open(out / "crops_manifest.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
            w_.writeheader(); w_.writerows(manifest)
    if missing:
        with open(out / "missing_grid.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(missing[0].keys()))
            w_.writeheader(); w_.writerows(missing)

    print(f"\n{'='*70}")
    print(f"เสร็จ ({time.time()-t0:.0f}s)")
    print(f"{'='*70}")
    print(f"  ภาพต้นทาง                : {len(files)}")
    print(f"  ครอปได้ (ผ่านเกณฑ์)       : {n_crops}")
    print(f"  ข้าม (เล็กกว่า {a.min_crop_size}px)   : {n_skipped_small}")
    print(f"  ไม่เจอกริดเลย            : {len(missing)}")
    print(f"\n  crops     -> {out}/*.jpg  ({n_crops} ไฟล์)")
    print(f"  manifest  -> {out/'crops_manifest.csv'}")
    if missing:
        print(f"  [!] ภาพที่ไม่เจอกริด {len(missing)} ไฟล์ -> {out/'missing_grid.csv'}")
        print(f"      -> ตรวจด้วยตา อาจต้องลด --grid-conf หรือ crop เอง")


if __name__ == "__main__":
    main()
