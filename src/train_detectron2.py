#!/usr/bin/env python3
"""
train_detectron2.py -- เทรน RetinaNet หรือ Faster R-CNN ใหม่ทั้งคู่ด้วย Detectron2
(framework จริงที่ใช้เทรนโมเดลเดิม เจอจาก C:\\pullen_work\\dtt2\\retinanet\\config.yaml
และ C:\\pullen_work\\dtt2\\fasterr\\config.yaml -- ไม่ใช่ torchvision ตามที่เดาไว้ก่อนหน้า)

ทำไมใช้ --base-config: เอา config.yaml เดิมที่เทรนจริงมาเป็นฐาน (backbone ResNet50-FPN,
NUM_CLASSES=2, INPUT size 1024, SOLVER, anchor ฯลฯ) ทุกอย่างเหมือนเดิมเป๊ะ -- แก้แค่
DATASETS.TRAIN/TEST กับ OUTPUT_DIR ให้ชี้ไปที่ข้อมูลชุดใหม่ (bbox_data/coco จาก
export_bbox_dataset.py, 137 train / 46 val จาก sd_data -- ไม่ใช่ 80/20 แบบเดิมที่
COCODataset/ ใช้อยู่ ซึ่งเป็นสาเหตุที่เทียบกับ StarDist ไม่แฟร์)
MODEL.WEIGHTS ใน config.yaml เดิมชี้ไป COCO-pretrained checkpoint อยู่แล้ว (ไม่ใช่
model_best.pth เก่า) เทรนจากจุดนั้นเหมือนเดิม -- เป็น "เทรนใหม่ทั้งหมด" ในความหมายที่
รันกระบวนการเทรนใหม่บนชุดข้อมูลที่แฟร์ ไม่ใช่ init แบบสุ่มล้วน (ถ้าต้องการ random-init
จริง ๆ เพิ่ม --from-scratch ได้ แต่ข้อมูล 137 ภาพเทรนน้อยเกินจะทำแบบนั้นให้ผลดี)

ต้องรันบนเครื่องที่มี detectron2 + GPU (เครื่องเดียวกับที่คุณรัน grid_pullen_detectron2_*.ipynb
อยู่แล้ว) -- ยังไม่เคยรันจริงในแซนด์บ็อกซ์นี้ (ไม่มี detectron2) เช็ค syntax แล้วเท่านั้น

    python train_detectron2.py --arch fasterrcnn ^
        --base-config "C:\\pullen_work\\dtt2\\fasterr\\config.yaml" ^
        --train-json "C:\\pullen_work\\claude_pullen\\bbox_data\\coco\\train.json" ^
        --train-imgdir "C:\\pullen_work\\claude_pullen\\bbox_data\\yolo\\images\\train" ^
        --val-json "C:\\pullen_work\\claude_pullen\\bbox_data\\coco\\val.json" ^
        --val-imgdir "C:\\pullen_work\\claude_pullen\\bbox_data\\yolo\\images\\val" ^
        --out "C:\\pullen_work\\claude_pullen\\model_faster"

    python train_detectron2.py --arch retinanet ^
        --base-config "C:\\pullen_work\\dtt2\\retinanet\\config.yaml" ^
        --train-json "C:\\pullen_work\\claude_pullen\\bbox_data\\coco\\train.json" ^
        --train-imgdir "C:\\pullen_work\\claude_pullen\\bbox_data\\yolo\\images\\train" ^
        --val-json "C:\\pullen_work\\claude_pullen\\bbox_data\\coco\\val.json" ^
        --val-imgdir "C:\\pullen_work\\claude_pullen\\bbox_data\\yolo\\images\\val" ^
        --out "C:\\pullen_work\\claude_pullen\\model_retina"

output: <out>/config.yaml (config ที่ใช้จริง เก็บไว้ให้ infer_detectron2.py โหลด) และ
<out>/model_final.pth -- สคริปต์ copy ให้เป็น <out>/model_best.pth ด้วย (ชื่อเดียวกับที่
notebook เดิมของคุณคาดหวัง)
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
    ap.add_argument("--arch", required=True, choices=["retinanet", "fasterrcnn"])
    ap.add_argument("--base-config", required=True, help="config.yaml เดิม (dtt2/retinanet หรือ dtt2/fasterr)")
    ap.add_argument("--train-json", required=True)
    ap.add_argument("--train-imgdir", required=True)
    ap.add_argument("--val-json", required=True)
    ap.add_argument("--val-imgdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-iter", type=int, default=None, help="ไม่ใส่ = ใช้ค่าจาก base config เดิม")
    ap.add_argument("--ims-per-batch", type=int, default=None)
    ap.add_argument("--base-lr", type=float, default=None)
    ap.add_argument("--warmup-iters", type=int, default=None,
                     help="ไม่ใส่ = auto-fix ถ้าค่าจาก base config >= max-iter ใหม่ (เดิม warmup ไม่ทันจบด้วยซ้ำ)")
    ap.add_argument("--steps", default=None, help="LR decay steps คั่นด้วย comma เช่น 1200,1550 "
                     "(ไม่ใส่ = auto-fix ถ้าค่าเดิมเกิน max-iter ใหม่)")
    ap.add_argument("--from-scratch", action="store_true",
                     help="random-init แทนการเริ่มจาก COCO-pretrained weights (ไม่แนะนำ -- ข้อมูลน้อยเกิน)")
    a = ap.parse_args()

    from detectron2.config import get_cfg
    from detectron2.data.datasets import register_coco_instances
    from detectron2.engine import DefaultTrainer

    train_name = f"pollen_{a.arch}_train"
    val_name = f"pollen_{a.arch}_val"
    register_coco_instances(train_name, {}, a.train_json, a.train_imgdir)
    register_coco_instances(val_name, {}, a.val_json, a.val_imgdir)

    cfg = get_cfg()
    cfg.merge_from_file(a.base_config)
    cfg.DATASETS.TRAIN = (train_name,)
    cfg.DATASETS.TEST = (val_name,)
    cfg.OUTPUT_DIR = a.out
    if a.max_iter is not None:
        cfg.SOLVER.MAX_ITER = a.max_iter
    if a.ims_per_batch is not None:
        cfg.SOLVER.IMS_PER_BATCH = a.ims_per_batch
    if a.base_lr is not None:
        cfg.SOLVER.BASE_LR = a.base_lr
    if a.from_scratch:
        cfg.MODEL.WEIGHTS = ""
    # base config เก็บ MODEL.WEIGHTS เป็น url ของ COCO-pretrained checkpoint อยู่แล้ว
    # (เหมือนตอนเทรนโมเดลเดิม) -- ไม่ต้องตั้งใหม่ ถ้าไม่ใช่ --from-scratch

    # base config เดิม: WARMUP_ITERS=1000, STEPS=(60000,80000) ตั้งไว้สำหรับเทรนยาวมาก
    # แต่ MAX_ITER เดิม=500 -- แปลว่า warmup ไม่เคยจบ และ LR ไม่เคย decay เลยตลอดการเทรน
    # (เป็นสาเหตุที่เป็นไปได้ว่าทำไม FasterRCNN/RetinaNet เดิม collapse ไม่ทาย non_viable เลย)
    # auto-fix ถ้าไม่ได้ระบุเอง: ให้ warmup จบที่ ~10% แรก และ decay ช่วงท้าย 70%/90%
    if a.warmup_iters is not None:
        cfg.SOLVER.WARMUP_ITERS = a.warmup_iters
    elif cfg.SOLVER.WARMUP_ITERS >= cfg.SOLVER.MAX_ITER:
        auto_warmup = max(1, cfg.SOLVER.MAX_ITER // 10)
        print(f"[auto-fix] WARMUP_ITERS เดิม ({cfg.SOLVER.WARMUP_ITERS}) >= MAX_ITER ใหม่ "
              f"({cfg.SOLVER.MAX_ITER}) -- warmup จะไม่มีวันจบ ปรับเป็น {auto_warmup}")
        cfg.SOLVER.WARMUP_ITERS = auto_warmup

    if a.steps is not None:
        cfg.SOLVER.STEPS = tuple(int(x) for x in a.steps.split(","))
    elif any(s >= cfg.SOLVER.MAX_ITER for s in cfg.SOLVER.STEPS):
        auto_steps = (int(0.7 * cfg.SOLVER.MAX_ITER), int(0.9 * cfg.SOLVER.MAX_ITER))
        print(f"[auto-fix] STEPS เดิม ({cfg.SOLVER.STEPS}) เกิน MAX_ITER ใหม่ "
              f"({cfg.SOLVER.MAX_ITER}) -- LR จะไม่เคย decay ปรับเป็น {auto_steps}")
        cfg.SOLVER.STEPS = auto_steps

    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    with open(Path(cfg.OUTPUT_DIR) / "config.yaml", "w") as f:
        f.write(cfg.dump())

    print(f"arch={a.arch}  train={train_name} ({a.train_imgdir})  val={val_name} ({a.val_imgdir})")
    print(f"MAX_ITER={cfg.SOLVER.MAX_ITER}  IMS_PER_BATCH={cfg.SOLVER.IMS_PER_BATCH}  BASE_LR={cfg.SOLVER.BASE_LR}")
    print(f"WARMUP_ITERS={cfg.SOLVER.WARMUP_ITERS}  STEPS={cfg.SOLVER.STEPS}")
    print(f"MODEL.WEIGHTS(start)={cfg.MODEL.WEIGHTS}")

    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()

    final_pth = Path(cfg.OUTPUT_DIR) / "model_final.pth"
    best_pth = Path(cfg.OUTPUT_DIR) / "model_best.pth"
    if final_pth.exists():
        shutil.copy2(final_pth, best_pth)

    print(f"\nเทรนเสร็จ -- {final_pth}")
    print(f"copy เป็น {best_pth} แล้ว (ชื่อเดียวกับที่ grid_pullen_detectron2_*.ipynb คาดหวัง)")
    print(f"config ที่ใช้จริงบันทึกที่ {Path(cfg.OUTPUT_DIR) / 'config.yaml'}")


if __name__ == "__main__":
    main()
