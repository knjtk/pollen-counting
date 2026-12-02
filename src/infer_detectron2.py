#!/usr/bin/env python3
"""
infer_detectron2.py -- รันโมเดล RetinaNet/Faster R-CNN (Detectron2) ที่เทรนด้วย
train_detectron2.py นับ viable/non_viable ต่อภาพ เขียน counts.csv schema เดียวกับ
สคริปต์ eval อื่นทั้งหมด (image,viable,non_viable,total)

category continuous_id ที่ Detectron2 map ให้จาก COCO json ของเรา (category_id 1=viable,
2=non_viable เรียงตาม id เสมอ) จะได้ pred_classes 0=viable, 1=non_viable คงที่ทุกครั้ง

    python infer_detectron2.py --arch fasterrcnn ^
        --config "C:\\pullen_work\\claude_pullen\\model_faster\\config.yaml" ^
        --weights "C:\\pullen_work\\claude_pullen\\model_faster\\model_best.pth" ^
        --img-dir "C:\\pullen_work\\claude_pullen\\bbox_data\\yolo\\images\\val" ^
        --out "C:\\pullen_work\\claude_pullen\\eval_faster" --conf 0.5

    python infer_detectron2.py --arch retinanet ^
        --config "C:\\pullen_work\\claude_pullen\\model_retina\\config.yaml" ^
        --weights "C:\\pullen_work\\claude_pullen\\model_retina\\model_best.pth" ^
        --img-dir "C:\\pullen_work\\claude_pullen\\bbox_data\\yolo\\images\\val" ^
        --out "C:\\pullen_work\\claude_pullen\\eval_retina" --conf 0.5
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

import numpy as np

import sys as _s
from pathlib import Path as _P
_s.path.insert(0, str(_P(__file__).resolve().parent))
from coco_dets import (load_image_ids, box_records, instance_records,  # noqa: E402
                        write as write_dets)

import csv
from pathlib import Path

CLASS_NAMES = ["viable", "non_viable"]  # continuous_id 0, 1 -- ตรงกับลำดับ category id ใน coco json เสมอ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["retinanet", "fasterrcnn"])
    ap.add_argument("--config", required=True, help="config.yaml ที่ train_detectron2.py บันทึกไว้")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", default="./d2_eval")
    ap.add_argument("--coco-gt", default="",
                     help="COCO ground-truth json for THIS split. Supplying it "
                          "writes dets.json for AP evaluation; image ids come "
                          "from it, never from directory order.")

    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tta", action="store_true",
                     help="detectron2 GeneralizedRCNNWithTTA -- multi-scale + hflip. "
                          "Given to the baselines so the TTA comparison is like for like.")
    ap.add_argument("--max-det", type=int, default=300,
                     help="TEST.DETECTIONS_PER_IMAGE -- detectron2 default is 100, which "
                          "silently truncates the densest images (val holds 171 grains)")
    a = ap.parse_args()

    import cv2
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    cfg = get_cfg()
    cfg.merge_from_file(a.config)
    cfg.MODEL.WEIGHTS = a.weights
    # Detectron2 caps predictions at TEST.DETECTIONS_PER_IMAGE = 100 by default.
    # Three val images contain more than 100 grains, so the baseline was being
    # cut off at exactly 100 on precisely the hardest images -- an artefact of a
    # config default, not a limit of the model. Raise it well above the maximum.
    cfg.TEST.DETECTIONS_PER_IMAGE = a.max_det
    cfg.MODEL.DEVICE = a.device
    if a.arch == "retinanet":
        cfg.MODEL.RETINANET.SCORE_THRESH_TEST = a.conf
    else:
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = a.conf

    predictor = DefaultPredictor(cfg)
    if a.tta:
        # DefaultPredictor has no TTA. GeneralizedRCNNWithTTA does its own
        # resizing, so it must be handed the ORIGINAL image -- and in the channel
        # order the model was configured for. cv2 gives BGR; only convert when
        # cfg.INPUT.FORMAT is RGB, exactly as DefaultPredictor does.
        import torch
        from detectron2.modeling import GeneralizedRCNNWithTTA
        cfg.defrost()
        cfg.TEST.AUG.ENABLED = True
        if not cfg.TEST.AUG.MIN_SIZES:
            s = cfg.INPUT.MIN_SIZE_TEST
            cfg.TEST.AUG.MIN_SIZES = (int(s * 0.75), s, int(s * 1.25))
            cfg.TEST.AUG.MAX_SIZE = int(cfg.INPUT.MAX_SIZE_TEST * 1.25)
        cfg.TEST.AUG.FLIP = True
        cfg.freeze()
        tta_model = GeneralizedRCNNWithTTA(cfg, predictor.model)
        fmt = predictor.input_format

        def _predict(img):
            im = img[:, :, ::-1] if fmt == "RGB" else img
            h, w = im.shape[:2]
            inp = {"image": torch.as_tensor(np.ascontiguousarray(im.transpose(2, 0, 1))),
                   "height": h, "width": w}
            with torch.no_grad():
                return tta_model([inp])[0]

        predictor = _predict
        print(f"TTA enabled: scales={cfg.TEST.AUG.MIN_SIZES} flip={cfg.TEST.AUG.FLIP} "
              f"input_format={fmt}")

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
        img = cv2.imread(str(f))  # Detectron2 รับ BGR ตรง ๆ (เหมือน notebook เดิม)
        if img is None:
            print(f"  [warn] อ่านไม่ได้: {f}")
            continue
        pred = predictor(img)
        classes = pred["instances"].pred_classes.cpu().tolist()
        n_v = sum(1 for c in classes if c == 0)
        n_nv = sum(1 for c in classes if c == 1)
        rows.append({"image": f.stem, "viable": n_v, "non_viable": n_nv, "total": n_v + n_nv})
        if img_ids is not None:
            iid = img_ids.get(f.stem)
            if iid is None:
                missing_ids.append(f.stem)
            else:
                ins = pred["instances"].to("cpu")
                all_dets.extend(box_records(iid, ins.pred_boxes.tensor.numpy(),
                                             [int(c) + 1 for c in classes],
                                             ins.scores.numpy().tolist()))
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
