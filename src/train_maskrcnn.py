#!/usr/bin/env python3
"""
train_maskrcnn.py -- เทรน Mask R-CNN (Detectron2) เป็นอีก baseline สำหรับเปเปอร์

ต่างจาก train_detectron2.py (RetinaNet/FasterRCNN):
  - ใช้ config Mask R-CNN จาก detectron2 model_zoo โดยตรง (ไม่ต้องมี base-config เอง)
  - เปิด MASK_ON = True (ต้องมี segmentation polygon ใน COCO ann -- ใช้ coco_with_masks/)
  - loss เพิ่ม mask loss นอกจาก bbox + class loss ที่ FasterRCNN มีอยู่แล้ว

**เหตุผลที่มี Mask R-CNN**: reviewer ของ ETASR/journal ทั่วไปคาดหวังตัวนี้เป็น baseline
ของ instance segmentation ทุกเปเปอร์ ไม่มีคือหลุด standard

    python train_maskrcnn.py --train-json "..\\bbox_data_v2\\coco_with_masks\\train.json" \\
        --train-imgdir "..\\bbox_data_v2\\yolo\\images\\train" \\
        --val-json "..\\bbox_data_v2\\coco_with_masks\\val.json" \\
        --val-imgdir "..\\bbox_data_v2\\yolo\\images\\val" \\
        --out "..\\models_v2\\maskrcnn" --max-iter 1750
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
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-json", required=True)
    ap.add_argument("--train-imgdir", required=True)
    ap.add_argument("--val-json", required=True)
    ap.add_argument("--val-imgdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
                     help="detectron2 model_zoo config (default: Mask R-CNN R50-FPN 3x)")
    # ---- fair-comparison settings -------------------------------------------
    # These MUST match what train_detectron2.py gives RetinaNet and FasterRCNN,
    # otherwise the baseline comparison is meaningless. The model_zoo defaults
    # (ims_per_batch=2, min_size 640-800, lr 0.001) are NOT the same thing:
    # on v4's first run they gave Mask R-CNN 6x fewer images and a 1.6x smaller
    # grain, which is a handicap a reviewer would spot immediately.
    ap.add_argument("--max-iter", type=int, default=2200,
                     help="ต้องเท่ากับ train_detectron2.py เพื่อเทียบยุติธรรม")
    ap.add_argument("--ims-per-batch", type=int, default=12,
                     help="เท่ากับ RetinaNet/FasterRCNN (ลดเป็น 8 ถ้า GPU OOM)")
    ap.add_argument("--base-lr", type=float, default=0.0001,
                     help="เท่ากับ RetinaNet/FasterRCNN")
    ap.add_argument("--min-size", type=int, default=1024,
                     help="ด้านสั้นตอนเทรน/เทสต์ -- เมล็ดเล็กมาก ห้ามย่อภาพ")
    ap.add_argument("--max-size", type=int, default=1024)
    ap.add_argument("--num-workers", type=int, default=2)
    a = ap.parse_args()

    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.data.datasets import register_coco_instances
    from detectron2.engine import DefaultTrainer

    train_name = "pollen_maskrcnn_train"
    val_name = "pollen_maskrcnn_val"
    register_coco_instances(train_name, {}, a.train_json, a.train_imgdir)
    register_coco_instances(val_name, {}, a.val_json, a.val_imgdir)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(a.config))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(a.config)
    cfg.DATASETS.TRAIN = (train_name,)
    cfg.DATASETS.TEST = (val_name,)
    cfg.DATALOADER.NUM_WORKERS = a.num_workers
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2   # viable, non_viable
    cfg.MODEL.MASK_ON = True
    cfg.SOLVER.IMS_PER_BATCH = a.ims_per_batch
    cfg.SOLVER.BASE_LR = a.base_lr
    cfg.SOLVER.MAX_ITER = a.max_iter
    # Fix the input resolution instead of inheriting the model_zoo's multi-scale
    # 640-800 range. A grain is ~27 px across in a ~1195 px image; resizing the
    # short edge to 640 shrinks it to ~14 px and destroys the signal.
    cfg.INPUT.MIN_SIZE_TRAIN = (a.min_size,)
    cfg.INPUT.MIN_SIZE_TEST = a.min_size
    cfg.INPUT.MAX_SIZE_TRAIN = a.max_size
    cfg.INPUT.MAX_SIZE_TEST = a.max_size
    # auto-fix LR schedule เหมือน train_detectron2.py (กันปัญหา warmup ไม่ทันจบ)
    auto_warmup = max(1, a.max_iter // 10)
    cfg.SOLVER.WARMUP_ITERS = auto_warmup
    cfg.SOLVER.STEPS = (int(0.7 * a.max_iter), int(0.9 * a.max_iter))
    cfg.SOLVER.CHECKPOINT_PERIOD = max(500, a.max_iter // 3)
    cfg.OUTPUT_DIR = str(out)

    print(f"config: {a.config}")
    print(f"MAX_ITER={a.max_iter}  IMS_PER_BATCH={a.ims_per_batch}  "
          f"BASE_LR={a.base_lr}  MIN_SIZE={a.min_size}  MAX_SIZE={a.max_size}")
    print(f"  -> {a.max_iter * a.ims_per_batch} image passes "
          f"(must match RetinaNet/FasterRCNN for the comparison to be fair)")
    print(f"max_iter={a.max_iter}  warmup={auto_warmup}  steps={cfg.SOLVER.STEPS}")
    print(f"train={train_name} ({a.train_imgdir})")
    print(f"val={val_name} ({a.val_imgdir})")
    print(f"output={out}")

    with open(out / "config.yaml", "w") as fh:
        fh.write(cfg.dump())

    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()

    # copy model_final.pth -> model_best.pth เพื่อให้ infer script โหลดได้
    src = out / "model_final.pth"
    if src.exists():
        shutil.copy2(src, out / "model_best.pth")
        print(f"copied {src} -> {out}/model_best.pth")

    print(f"\nเสร็จ -> {out}")


if __name__ == "__main__":
    main()
