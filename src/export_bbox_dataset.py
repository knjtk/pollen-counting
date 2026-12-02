#!/usr/bin/env python3
"""
export_bbox_dataset.py -- แปลง dataset_clean (LabelMe polygon) เป็น bounding-box
dataset สำหรับเทรน object detector (YOLO / RetinaNet / Faster R-CNN) ให้ใช้
train/val split "ชุดเดียวกันเป๊ะ" กับที่ StarDist ใช้ (sd_data/train, sd_data/val)

ทำไมต้องอ้างจาก sd_data แทนการสุ่ม split ใหม่: ภาพใน sd_data/val คือภาพที่ StarDist
ไม่เคยเห็นตอนเทรน -- ถ้า YOLO/Retina/Faster สุ่ม split เอง อาจมีบางภาพไป "รั่ว" เข้า
train ของโมเดลนึงแต่เป็น val ของอีกโมเดล ทำให้เทียบกันไม่แฟร์ตามที่ผู้ใช้กังวล
สคริปต์นี้จึงอ่าน stem จาก sd_data/{train,val}/images (เฉพาะที่ไม่ใช่ synth_*) แล้วดึง
ภาพต้นฉบับความละเอียดเต็ม + json จาก dataset_clean ตาม stem เดียวกันเป๊ะ

bbox ต่อ shape = min/max ของ polygon points (clip ขอบภาพ) -- class 0=viable, 1=non_viable

    python export_bbox_dataset.py \\
        --labelme "C:\\pullen_work\\claude_pullen\\dataset_clean" \\
        --sd-data "C:\\pullen_work\\claude_pullen\\StarDist_predict\\sd_data" \\
        --out "C:\\pullen_work\\claude_pullen\\bbox_data"

output:
  bbox_data/yolo/images/{train,val}/*.jpg
  bbox_data/yolo/labels/{train,val}/*.txt      (YOLO: cls cx cy w h, normalized 0-1)
  bbox_data/yolo/dataset.yaml
  bbox_data/coco/{train,val}.json              (COCO -- image root = bbox_data/yolo/images/<split>)
  bbox_data/split_stems.json                   (บันทึก train/val stem ที่ใช้ ให้ script อื่นเช็คย้อนหลังได้)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

CLASS_NAMES = ["viable", "non_viable"]
CLASS_ID = {"viable": 0, "non_viable": 1}


def get_split_stems(sd_data_dir):
    """คืน {"train": [...], "val": [...]} จาก sd_data/{split}/images ไม่เอา synth_*"""
    out = {}
    for split in ("train", "val"):
        d = Path(sd_data_dir) / split / "images"
        if not d.exists():
            sys.exit(f"ไม่พบ {d} -- ต้องรัน train_stardist.py prep ก่อน หรือชี้ --sd-data ให้ถูก")
        stems = sorted(p.stem for p in d.glob("*.png") if not p.stem.startswith("synth_"))
        out[split] = stems
    overlap = set(out["train"]) & set(out["val"])
    if overlap:
        sys.exit(f"BUG: มี stem ซ้ำกันระหว่าง train/val ({len(overlap)} ตัว) -- หยุดก่อนข้อมูลรั่ว")
    return out


def polygon_to_bbox(points, img_w, img_h):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = max(0.0, min(xs)), min(float(img_w), max(xs))
    y0, y1 = max(0.0, min(ys)), min(float(img_h), max(ys))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def load_labelme_boxes(json_path, img_path=None):
    """
    คืน (img_w, img_h, [(cls_id, x0,y0,x1,y1), ...])
    ตัด annotation ซ้ำสนิทก่อน (bug ที่เจอใน dataset_clean: 3 อัน ใน 2 ภาพ) เพื่อให้ตรงกับ
    prep_sd_data_v2.py -- ทุก pipeline (StarDist, UNet, YOLO, Faster, Retina) จะเห็น
    GT ชุดเดียวกันเป๊ะ

    **อ่านขนาดจากไฟล์ภาพจริงถ้าส่ง img_path มา** ไม่เชื่อ imageWidth/imageHeight ใน json
    เพราะเจอเคสจริง (cropped_IMG_C_225) ที่ json บอก 1208x1203 แต่ไฟล์จริง 1171x1167
    -> detectron2 check_image_size โยน SizeMismatchError ทันที เทรนไม่ผ่าน
    (ตรวจแล้วว่า polygon ทุกจุดอยู่ในขอบภาพจริง = พิกัดถูก metadata ผิดเฉย ๆ)
    """
    from prep_sd_data_v2 import drop_duplicate_shapes

    d = json.load(open(json_path, encoding="utf-8"))
    img_w, img_h = d["imageWidth"], d["imageHeight"]
    if img_path is not None:
        import cv2
        im = cv2.imread(str(img_path))
        if im is not None:
            real_h, real_w = im.shape[:2]
            if (real_w, real_h) != (img_w, img_h):
                print(f"  [fix] {Path(json_path).name}: json บอก {img_w}x{img_h} "
                      f"แต่ไฟล์จริง {real_w}x{real_h} -- ใช้ขนาดจริง", file=sys.stderr)
                img_w, img_h = real_w, real_h
    # imageWidth/imageHeight in the labelme json can be stale if the image file was
    # regenerated after annotating (found on cropped_IMG_C_225: json said 1208x1203,
    # file is 1171x1167). That corrupts both the COCO width/height and the YOLO
    # normalisation, so trust the actual image file whenever we can read it.
    try:
        from PIL import Image
        img_path = Path(json_path).parent / d.get("imagePath", "")
        if img_path.is_file():
            real_w, real_h = Image.open(img_path).size
            if (real_w, real_h) != (img_w, img_h):
                print(f"  [warn] {json_path.name}: json says {img_w}x{img_h} but image is "
                      f"{real_w}x{real_h} -- using the image", file=sys.stderr)
                img_w, img_h = real_w, real_h
    except Exception as exc:  # pillow missing / unreadable image -- keep json values
        print(f"  [warn] {json_path.name}: cannot verify image size ({exc})", file=sys.stderr)
    shapes, n_dup = drop_duplicate_shapes(d.get("shapes", []))
    if n_dup:
        print(f"  {json_path.name}: ตัด annotation ซ้ำ {n_dup} อัน", file=sys.stderr)
    boxes = []
    for shp in shapes:
        label = shp["label"]
        if label not in CLASS_ID:
            print(f"  [warn] {json_path.name}: label แปลกไป '{label}' -- ข้าม", file=sys.stderr)
            continue
        bbox = polygon_to_bbox(shp["points"], img_w, img_h)
        if bbox is None:
            continue
        boxes.append((CLASS_ID[label], *bbox))
    return img_w, img_h, boxes


def write_yolo_label(txt_path, img_w, img_h, boxes):
    lines = []
    for cls_id, x0, y0, x1, y1 in boxes:
        cx = (x0 + x1) / 2 / img_w
        cy = (y0 + y1) / 2 / img_h
        w = (x1 - x0) / img_w
        h = (y1 - y0) / img_h
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    txt_path.write_text("\n".join(lines), encoding="utf-8")


def build_coco_split(src_index, stems, split_name):
    """src_index: {stem: (img_path, json_path)} จาก build_source_index()"""
    images, annotations = [], []
    ann_id = 1
    for img_id, stem in enumerate(stems, 1):
        ip, jp = src_index[stem]
        img_w, img_h, boxes = load_labelme_boxes(jp, ip)
        images.append({"id": img_id, "file_name": f"{stem}.jpg", "width": img_w, "height": img_h})
        for cls_id, x0, y0, x1, y1 in boxes:
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": cls_id + 1,  # COCO cat_id 1-indexed
                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                "area": round((x1 - x0) * (y1 - y0), 2), "iscrowd": 0,
            })
            ann_id += 1
    categories = [{"id": i + 1, "name": n} for i, n in enumerate(CLASS_NAMES)]
    return {"images": images, "annotations": annotations, "categories": categories}


def build_source_index(labelme_dirs):
    """
    index stem -> (image_path, json_path) จากหลายโฟลเดอร์ LabelMe

    จำเป็นตั้งแต่ sd_data_v3 เพราะข้อมูลกระจายอยู่ 2 ที่:
      dataset_clean/        183 ภาพเดิม
      test_set_eva_poly/    50 ภาพที่รวมเข้ามาภายหลัง (คนละโฟลเดอร์)
    ถ้าโฟลเดอร์หลังมี stem ซ้ำกับก่อนหน้า ตัวหลังจะทับ (ประกาศทีหลัง = ชนะ)
    """
    index = {}
    for d in labelme_dirs:
        d = Path(d)
        if not d.exists():
            print(f"  [เตือน] ไม่พบโฟลเดอร์ {d} -- ข้าม", file=sys.stderr)
            continue
        n_found = 0
        for jf in sorted(d.glob("*.json")):
            img = None
            for ext in (".jpg", ".jpeg", ".png"):
                p = jf.with_suffix(ext)
                if p.exists():
                    img = p
                    break
            if img is None:
                continue
            index[jf.stem] = (img, jf)
            n_found += 1
        print(f"  {d}: {n_found} ภาพ")
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelme", required=True, action="append",
                     help="โฟลเดอร์ LabelMe (.jpg/.png + .json) -- ใส่ซ้ำได้หลายครั้ง "
                          "เช่น --labelme dataset_clean --labelme test_set_eva_poly")
    ap.add_argument("--sd-data", required=True, help="sd_data/ ที่มี train/val split ของ StarDist")
    ap.add_argument("--out", required=True, help="โฟลเดอร์ output")
    a = ap.parse_args()

    out = Path(a.out)
    print("สร้าง index ของแหล่งภาพ:")
    src_index = build_source_index(a.labelme)
    print(f"  รวม {len(src_index)} ภาพจาก {len(a.labelme)} โฟลเดอร์\n")

    splits = get_split_stems(a.sd_data)
    print(f"train stem = {len(splits['train'])} ภาพ, val stem = {len(splits['val'])} ภาพ "
          f"(อ้างจาก sd_data -- ชุดเดียวกับที่ StarDist ใช้เป๊ะ)")

    missing = [s for st in splits.values() for s in st if s not in src_index]
    if missing:
        sys.exit(f"ไม่พบ {len(missing)} stem ในโฟลเดอร์ LabelMe ที่ให้มา: {missing[:5]}\n"
                 f"-> เพิ่ม --labelme <โฟลเดอร์ที่มีภาพเหล่านี้>")

    yolo_dir = out / "yolo"
    coco_dir = out / "coco"
    n_boxes_total = {"viable": 0, "non_viable": 0}

    for split, stems in splits.items():
        img_out = yolo_dir / "images" / split
        lbl_out = yolo_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for stem in stems:
            src_img, src_json = src_index[stem]
            # เขียนเป็น .jpg เสมอ (ผู้บริโภคอย่าง COCO/YOLO อ้าง .jpg) -- แปลงถ้าต้นทางเป็น png
            dst_jpg = img_out / f"{stem}.jpg"
            if src_img.suffix.lower() in (".jpg", ".jpeg"):
                shutil.copy2(src_img, dst_jpg)
            else:
                import cv2
                im = cv2.imread(str(src_img))
                cv2.imwrite(str(dst_jpg), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            img_w, img_h, boxes = load_labelme_boxes(src_json, dst_jpg)
            write_yolo_label(lbl_out / f"{stem}.txt", img_w, img_h, boxes)
            for cls_id, *_ in boxes:
                n_boxes_total[CLASS_NAMES[cls_id]] += 1

        coco = build_coco_split(src_index, stems, split)
        coco_dir.mkdir(parents=True, exist_ok=True)
        json.dump(coco, open(coco_dir / f"{split}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"  {split}: {len(stems)} ภาพ, {len(coco['annotations'])} bbox -> "
              f"{img_out} / {lbl_out} / {coco_dir / (split + '.json')}")

    # เขียน path แบบ relative (".") แทน absolute -- ultralytics แก้ path เทียบกับที่ตั้งของ
    # dataset.yaml เองอยู่แล้ว ทำให้ย้ายโฟลเดอร์หรือรันข้ามเครื่อง/ข้าม OS ได้โดยไม่พัง
    # (เจอปัญหาจริง: export จาก sandbox Linux เขียน /sessions/... ลงไป พอรันบน Windows
    #  ultralytics ตีความเป็น C:\sessions\... แล้วหาไฟล์ไม่เจอ)
    yaml_path = yolo_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: .\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n",
        encoding="utf-8",
    )
    json.dump(splits, open(out / "split_stems.json", "w", encoding="utf-8"), indent=2)

    print(f"\nรวม bbox: viable={n_boxes_total['viable']} non_viable={n_boxes_total['non_viable']}")
    print(f"เขียน {yaml_path}")
    print(f"บันทึก {out / 'split_stems.json'} (ใช้เช็คย้อนหลังว่าทุกโมเดลใช้ split เดียวกันจริง)")


if __name__ == "__main__":
    main()
