#!/usr/bin/env python3
"""
infer_maskrcnn.py -- inference Mask R-CNN บน val set แล้วเขียน counts.csv ตาม schema
มาตรฐาน (image,viable,non_viable,total)

ต่างจาก infer_detectron2.py:
  - ใช้ instance mask output (นอกเหนือจาก bbox) -- แม้ output สุดท้ายจะยัง count เหมือนกัน
  - ไม่ต้องระบุ --arch เพราะเป็น Mask R-CNN โดยเฉพาะ

    python infer_maskrcnn.py --config "..\\models_v2\\maskrcnn\\config.yaml" \\
        --weights "..\\models_v2\\maskrcnn\\model_best.pth" \\
        --img-dir "..\\bbox_data_v2\\yolo\\images\\val" \\
        --out "..\\eval_maskrcnn_v2" --conf 0.5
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

import cv2
import numpy as np

import sys as _s
from pathlib import Path as _P
_s.path.insert(0, str(_P(__file__).resolve().parent))
from coco_dets import (load_image_ids, box_records, mask_records,  # noqa: E402
                        write as write_dets)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--coco-gt", default="",
                     help="COCO ground-truth json for THIS split. Supplying it "
                          "writes dets.json for AP evaluation; image ids come "
                          "from it, never from directory order.")

    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--tta", action="store_true",
                     help="detectron2 GeneralizedRCNNWithTTA -- multi-scale + hflip. "
                          "Given to the baselines so the TTA comparison is like for like.")
    ap.add_argument("--max-det", type=int, default=300,
                     help="TEST.DETECTIONS_PER_IMAGE -- detectron2 default is 100, which "
                          "silently truncates the densest images (val holds 171 grains)")
    a = ap.parse_args()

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
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = a.conf
    cfg.MODEL.MASK_ON = True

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

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "vis").mkdir(exist_ok=True)
    EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    src = Path(a.img_dir)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXT)
    if not files:
        sys.exit(f"ไม่พบไฟล์ภาพใน {src}")
    print(f"เจอ {len(files)} ภาพ  conf_thresh={a.conf}")

    rows = []
    all_dets, missing_ids, img_ids = [], [], None
    if a.coco_gt:
        img_ids = load_image_ids(a.coco_gt)
        print(f"COCO detections enabled; {len(img_ids)} image ids from {a.coco_gt}")
    for i, f in enumerate(files, 1):
        bgr = cv2.imread(str(f))
        if bgr is None:
            continue
        pred = predictor(bgr)
        inst = pred["instances"].to("cpu")
        classes = inst.pred_classes.numpy() if len(inst) else np.array([], dtype=int)
        n_v = int((classes == 0).sum())  # ROI_HEADS 0-indexed: 0=viable, 1=non_viable
        n_nv = int((classes == 1).sum())
        rows.append({"image": f.name, "viable": n_v, "non_viable": n_nv, "total": n_v + n_nv})
        if img_ids is not None:
            iid = img_ids.get(f.stem)
            if iid is None:
                missing_ids.append(f.stem)
            else:
                # ROI_HEADS classes are 0-indexed; COCO categories are 1,2
                cids = [int(c) + 1 for c in classes]
                scs = inst.scores.numpy().tolist() if len(inst) else []
                if inst.has("pred_masks"):
                    # one record per mask -- these overlap, so they must not be
                    # painted into a shared label image
                    all_dets.extend(mask_records(iid, inst.pred_masks.numpy(),
                                                  cids, scs, want_segm=True))
                else:
                    all_dets.extend(box_records(iid, inst.pred_boxes.tensor.numpy(),
                                                 cids, scs))

        # visualize mask output
        vis = bgr.copy()
        if len(inst) > 0 and inst.has("pred_masks"):
            masks = inst.pred_masks.numpy()
            for m, c in zip(masks, classes):
                color = (60, 60, 235) if c == 0 else (60, 200, 60)
                contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                                 cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, color, 1)
        cv2.imwrite(str(out / "vis" / f"{f.stem}_pred.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])

        if i % 10 == 0 or i == len(files):
            print(f"  [{i:>3}/{len(files)}] {f.name}  v={n_v} nv={n_nv}")

    if img_ids is not None:
        if missing_ids:
            raise SystemExit(f"{len(missing_ids)} images have no COCO id, e.g. "
                             f"{missing_ids[:3]} -- wrong --coco-gt for this split?")
        write_dets(all_dets, out / "dets.json")

    with open(out / "counts.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print(f"\nบันทึก {out/'counts.csv'} และ vis/*_pred.jpg -> {out}")


if __name__ == "__main__":
    main()
