#!/usr/bin/env python3
"""
prep_sd_data_v2.py -- สร้าง sd_data ใหม่จาก LabelMe ปัจจุบัน โดยแก้ 2 ปัญหาที่ตรวจพบใน
sd_data เดิม (17/183 ภาพมี mask ไม่ตรงกับ LabelMe รวมคลาดเคลื่อน 43 เมล็ด)

ปัญหาที่ 1 -- rasterize แล้วเมล็ดหาย (14 ภาพ, mask < LabelMe)
    shapes_to_instances() เดิมวาด polygon เรียงจากใหญ่ไปเล็ก แล้วเขียนทับกันตรง ๆ
    (inst[m>0] = k) polygon ที่ถูก polygon อื่นทับ "จนหมดทั้งชิ้น" จะไม่เหลือพิกเซลเลย
    -> instance นั้นหายไปจาก mask ทั้งที่คนกำกับไว้จริง
    วิธีแก้: หลังวาดเสร็จ ตรวจว่าทุก shape ยังมีพิกเซลอยู่ ถ้าหายให้ปั๊ม "แกนกลาง" ของ
    shape นั้นทับกลับลงไป (ใช้ erode ก่อน ถ้า erode แล้วหมดก็ใช้จุดศูนย์กลาง) -- ยอมให้
    กินพื้นที่เพื่อนบ้านเล็กน้อย ดีกว่าทำเมล็ดหายไปทั้งเม็ด เพราะงานนี้คือการ "นับ"

ปัญหาที่ 2 -- dataset_clean ถูกแก้หลัง prep (3 ภาพ, mask > LabelMe)
    แก้ได้เองโดยการ prep ใหม่จาก LabelMe ปัจจุบัน (ตัวนี้)

**สำคัญที่สุด: ต้องคง train/val split เดิมเป๊ะ** ไม่สุ่มใหม่ -- ไม่งั้นเทียบกับผลของ
StarDist/YOLO/RetinaNet/FasterRCNN/SAHI ที่รันไปแล้วไม่ได้เลย (โมเดลพวกนั้นเทรนด้วย
split เดิม ถ้าสุ่มใหม่ ภาพที่เคยเป็น train จะกลายเป็น val = data leak)
สคริปต์นี้จึงดึง split จาก sd_data เดิมโดยตรง (อ่านชื่อไฟล์ใน train/images, val/images)
แนวเดียวกับที่ export_bbox_dataset.py ทำ

    python prep_sd_data_v2.py --labelme dataset_clean --old-sd sd_data --synth synth --out sd_data_v2

เขียนเป็นโฟลเดอร์ใหม่ (ไม่ทับ sd_data เดิม) เพื่อให้ย้อนกลับได้และเทียบกันได้
"""
import argparse
import base64
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


def load_labelme(json_path):
    d = json.loads(Path(json_path).read_text(encoding="utf-8"))
    img = None
    if d.get("imageData"):
        buf = np.frombuffer(base64.b64decode(d["imageData"]), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        for ext in (".jpg", ".jpeg", ".png"):
            p = Path(json_path).with_suffix(ext)
            if p.exists():
                img = cv2.imread(str(p))
                break
    if img is None:
        p = Path(json_path).parent / Path(d.get("imagePath", "")).name
        if p.exists():
            img = cv2.imread(str(p))
    return img, d.get("shapes", [])


def drop_duplicate_shapes(shapes):
    """
    ตัด annotation ที่ซ้ำสนิท (ศูนย์กลาง + พื้นที่ + label ตรงกันเป๊ะ) = คนกำกับกดซ้ำ
    บนเมล็ดเดียวกันหลายครั้ง ไม่ใช่เมล็ดจริงหลายเม็ด

    ตรวจจากข้อมูลจริงพบ 3 อันใน 2 ภาพ (0b3276e5 กดซ้ำ 3 ครั้งบนเมล็ดเดียว, cropped_IMG_C_040
    ซ้ำ 1) -- ถ้าไม่ตัด GT จะนับเกินจริง และ mask จะมี instance หายเพราะถูกทับสนิท

    คืน (shapes ที่เหลือ, จำนวนที่ตัดออก)
    """
    seen = set()
    out = []
    n_dup = 0
    for s in shapes:
        p = np.array(s["points"], np.float32)
        key = (round(float(p[:, 0].mean()), 1), round(float(p[:, 1].mean()), 1),
               round(float(cv2.contourArea(p)), 1), s["label"])
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        out.append(s)
    return out, n_dup


def shapes_to_instances_safe(shapes, h, w):
    """
    rasterize polygon -> instance label uint16 โดย **รับประกันว่าไม่มี shape ไหนหาย**

    คืน (inst, cls, n_recovered) โดย n_recovered = จำนวน shape ที่ถูกทับหมดแล้วต้องกู้คืน
    (ควรเรียก drop_duplicate_shapes() ก่อน ไม่งั้นจะไปกู้ annotation ซ้ำกลับมาเป็นเมล็ดปลอม)
    """
    inst = np.zeros((h, w), np.uint16)
    cls = np.zeros((h, w), np.uint8)

    polys = []
    for i, s in enumerate(shapes):
        p = np.array(s["points"], np.float32)
        polys.append((cv2.contourArea(p), i))
    order = [i for _, i in sorted(polys, key=lambda t: -t[0])]  # ใหญ่ -> เล็ก (เล็กทับใหญ่)

    # วาดทีเดียวจบ ไม่เก็บ mask เต็มภาพของทุก polygon ไว้ (ภาพที่มี 90 เมล็ดจะกิน ~128MB
    # และช้ามาก) -- เก็บแค่ bbox ไว้ ค่อยคำนวณ mask เฉพาะตัวที่หายจริงทีหลัง (หายน้อยมาก)
    bboxes = {}
    for k, i in enumerate(order, 1):
        p = np.array(shapes[i]["points"], np.int32)
        x0, y0 = np.clip(p[:, 0].min(), 0, w - 1), np.clip(p[:, 1].min(), 0, h - 1)
        x1, y1 = np.clip(p[:, 0].max() + 1, 1, w), np.clip(p[:, 1].max() + 1, 1, h)
        bboxes[k] = (int(x0), int(y0), int(x1), int(y1))
        sub = np.zeros((int(y1 - y0), int(x1 - x0)), np.uint8)
        cv2.fillPoly(sub, [p - [int(x0), int(y0)]], 1)
        region_i = inst[y0:y1, x0:x1]
        region_c = cls[y0:y1, x0:x1]
        region_i[sub > 0] = k
        region_c[sub > 0] = 1 if shapes[i]["label"] == "viable" else 2

    # ---- กู้ instance ที่ถูกทับจนไม่เหลือพิกเซล
    present = set(int(v) for v in np.unique(inst) if v > 0)
    n_recovered = 0
    for k, i in enumerate(order, 1):
        if k in present:
            continue
        p = np.array(shapes[i]["points"], np.int32)
        x0, y0, x1, y1 = bboxes[k]
        sub = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(sub, [p - [x0, y0]], 1)
        core = cv2.erode(sub, np.ones((3, 3), np.uint8))
        if core.sum() == 0:
            core = sub
        if core.sum() == 0:  # polygon เล็กจนไม่มีพิกเซลเลย (จุดเดียว/เส้น) -- ปั๊มที่ศูนย์กลาง
            cx = int(round(float(p[:, 0].mean()))) - x0
            cy = int(round(float(p[:, 1].mean()))) - y0
            core = np.zeros_like(sub)
            if 0 <= cy < core.shape[0] and 0 <= cx < core.shape[1]:
                core[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2] = 1
        if core.sum() == 0:
            continue
        inst[y0:y1, x0:x1][core > 0] = k
        cls[y0:y1, x0:x1][core > 0] = 1 if shapes[i]["label"] == "viable" else 2
        n_recovered += 1

    return inst, cls, n_recovered


def get_split_from_old(old_sd):
    """ดึง split เดิมจาก sd_data เก่า (ไม่สุ่มใหม่ -- ต้องคงให้ตรงเป๊ะเพื่อเทียบกับผลเดิมได้)"""
    split = {}
    for name in ("train", "val"):
        d = Path(old_sd) / name / "images"
        if not d.exists():
            sys.exit(f"ไม่พบ {d} -- ต้องมี sd_data เดิมเพื่อคง split")
        for p in d.glob("*.png"):
            if p.stem.startswith("synth_") or p.stem.endswith("_cls"):
                continue
            split[p.stem] = name
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelme", default="dataset_clean")
    ap.add_argument("--old-sd", default="sd_data", help="sd_data เดิม (ใช้ดึง split เท่านั้น)")
    ap.add_argument("--synth", default="synth")
    ap.add_argument("--out", default="sd_data_v2")
    ap.add_argument("--skip", type=int, default=0,
                     help="ข้าม N ภาพแรก (ใช้แบ่งรันเป็นช่วงเมื่อสภาพแวดล้อมจำกัดเวลาต่อคำสั่ง)")
    ap.add_argument("--limit", type=int, default=0, help="ทำแค่ N ภาพ (0=ทั้งหมด)")
    ap.add_argument("--no-synth", action="store_true", help="ข้ามการคัดลอก synth")
    a = ap.parse_args()

    split = get_split_from_old(a.old_sd)
    n_tr_old = sum(1 for v in split.values() if v == "train")
    n_va_old = sum(1 for v in split.values() if v == "val")
    print(f"split เดิมที่ดึงมาได้: train {n_tr_old} / val {n_va_old} (ภาพจริง ไม่รวม synth)")

    out = Path(a.out)
    for sub in ["train/images", "train/masks", "val/images", "val/masks"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    jfs = sorted(Path(a.labelme).rglob("*.json"))
    print(f"LabelMe json ที่พบ: {len(jfs)}")
    if a.skip or a.limit:
        jfs = jfs[a.skip:(a.skip + a.limit) if a.limit else None]
        print(f"ทำช่วง [{a.skip}:{a.skip + len(jfs)}] = {len(jfs)} ภาพ")

    stats = {"train": 0, "val": 0}
    recovered_total = 0
    recovered_imgs = []
    missing_split = []
    mismatch = []
    dup_total = 0
    dup_imgs = []
    gt_counts = {}

    for jf in jfs:
        stem = jf.stem
        if stem not in split:
            missing_split.append(stem)
            continue
        img, shapes = load_labelme(jf)
        if img is None or not shapes:
            print(f"  [ข้าม] {stem}: อ่านภาพไม่ได้หรือไม่มี shape")
            continue
        shapes, n_dup = drop_duplicate_shapes(shapes)
        if n_dup:
            dup_total += n_dup
            dup_imgs.append((stem, n_dup))
        h, w = img.shape[:2]
        inst, cls, n_rec = shapes_to_instances_safe(shapes, h, w)

        n_mask = len([x for x in np.unique(inst) if x > 0])
        if n_mask != len(shapes):
            mismatch.append((stem, len(shapes), n_mask))
        gt_counts[stem] = {
            "split": split[stem],
            "viable": sum(1 for s in shapes if s["label"] == "viable"),
            "non_viable": sum(1 for s in shapes if s["label"] != "viable"),
            "total": len(shapes),
        }
        if n_rec:
            recovered_total += n_rec
            recovered_imgs.append((stem, n_rec))

        sp = split[stem]
        cv2.imwrite(str(out / sp / "images" / f"{stem}.png"), img)
        cv2.imwrite(str(out / sp / "masks" / f"{stem}.png"), inst)
        cv2.imwrite(str(out / sp / "masks" / f"{stem}_cls.png"), cls)
        stats[sp] += 1

    # ---- synth เข้า train เท่านั้น (val ต้องเป็นภาพจริงล้วน เหมือนเดิม)
    n_synth = 0
    sp_dir = Path(a.synth)
    if sp_dir.exists() and not a.no_synth:
        for ip in sorted((sp_dir / "images").glob("*.png")):
            mp = sp_dir / "masks" / f"{ip.stem}_instances.png"
            cp = sp_dir / "masks" / f"{ip.stem}_classes.png"
            if not mp.exists():
                continue
            shutil.copy(ip, out / "train" / "images" / f"{ip.stem}.png")
            shutil.copy(mp, out / "train" / "masks" / f"{ip.stem}.png")
            if cp.exists():
                shutil.copy(cp, out / "train" / "masks" / f"{ip.stem}_cls.png")
            n_synth += 1

    # เขียน GT อ้างอิงชุดเดียวออกมาด้วย -- ให้ทุกโมเดลวัดด้วยไฟล์นี้ ไม่ต้องคำนวณเองแยกกัน
    # (ที่ผ่านมา eval คนละตัวคำนวณ GT เองจากคนละแหล่ง แล้วไม่ตรงกัน 3 ภาพ เสียเวลาไล่หา)
    # append mode เพื่อรองรับการแบ่งรันเป็นช่วง -- เขียน header เฉพาะรอบแรก
    import csv as _csv
    gt_path = out / "gt_reference.csv"
    need_header = not gt_path.exists()
    with open(gt_path, "a", newline="", encoding="utf-8-sig") as fh:
        w_ = _csv.writer(fh)
        if need_header:
            w_.writerow(["image", "split", "viable", "non_viable", "total"])
        for stem in sorted(gt_counts):
            g = gt_counts[stem]
            w_.writerow([stem, g["split"], g["viable"], g["non_viable"], g["total"]])

    print(f"\n{'='*72}")
    print(f"เขียนแล้ว: train {stats['train']} (จริง) + {n_synth} (synth) = {stats['train']+n_synth}"
          f"   val {stats['val']} (จริงล้วน)")
    print(f"{'='*72}")
    print(f"annotation ซ้ำที่ตัดออก: {dup_total} อัน จาก {len(dup_imgs)} ภาพ")
    for stem, n in dup_imgs:
        print(f"    {stem[:44]:<46} ตัดซ้ำ {n}")
    print(f"instance ที่กู้คืนจากการถูกทับหมด: {recovered_total} เมล็ด จาก {len(recovered_imgs)} ภาพ")
    for stem, n in recovered_imgs[:10]:
        print(f"    {stem[:44]:<46} กู้คืน {n}")
    if len(recovered_imgs) > 10:
        print(f"    ... อีก {len(recovered_imgs)-10} ภาพ")

    if mismatch:
        print(f"\n[!] ยังมี {len(mismatch)} ภาพที่จำนวนไม่ตรงกับ LabelMe:")
        for stem, a_, b_ in mismatch[:10]:
            print(f"    {stem[:44]:<46} shapes={a_} mask={b_}")
    else:
        print("\nตรวจแล้ว: ทุกภาพมีจำนวน instance ใน mask ตรงกับ LabelMe เป๊ะ")

    if missing_split:
        print(f"\n[!] {len(missing_split)} ภาพใน LabelMe ที่ไม่อยู่ใน split เดิม (ไม่ถูกใช้): "
              f"{missing_split[:5]}")

    if stats["train"] != n_tr_old or stats["val"] != n_va_old:
        print(f"\n[!] split ไม่ตรงกับเดิม! (train {stats['train']} vs {n_tr_old}, "
              f"val {stats['val']} vs {n_va_old}) -- ตรวจก่อนใช้")
    else:
        print(f"\nsplit ตรงกับเดิมเป๊ะ (train {n_tr_old} / val {n_va_old}) -- เทียบกับผลเดิมได้")


if __name__ == "__main__":
    main()
