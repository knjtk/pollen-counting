# Counting overlapping tomato pollen on hemocytometer images

Code for my M.Eng. thesis and the paper **"Validation-Calibrated Selection for Counting Overlapping Tomato Pollen on Hemocytometer Images"**, accepted at **ACDSA 2027 (IEEE)**.

Karun Jaitiangkit, Sopon Phumeechanya, Parichat Sermwuthisarn · Department of Electrical Engineering, Silpakorn University

![pipeline](paper/figures/fig1_framework.png)

## The problem

A plant lab measures pollen viability by staining it, loading it into a hemocytometer and counting viable (magenta) and non-viable (pale) grains by hand. It is slow, and in crowded images grains overlap: **30.6% of grains touch a neighbour**. A detector that finds grains well can still count them badly, because touching grains get merged into one box or split into two.

## The approach

A small detector, then three selection stages whose constants are fitted on **validation images only**. The test split is read once.

1. **Grid localisation.** An oriented-box YOLO model finds the 1 mm counting square and rectifies the crop.
2. **Candidate detection.** YOLOv11n (2.6 M params) at 1024 px with a permissive confidence of 0.05, so the later stages see the full ranked list.
3. **Geometric re-scoring.** A logistic regression over 5 box features (confidence, aspect ratio, √area, area relative to the image median, size plausibility) predicts whether each box is a real grain. Boxes laid across two touching grains have odd shapes, and the detector's own confidence doesn't capture that.
4. **Scale-adaptive merging.** Boxes whose centres are closer than 0.40 × the image's median box side are duplicates. The radius scales with grain size in each image.
5. **Counting threshold**, chosen by leave-one-out on validation, so no image sets the threshold it is scored by.

## Results

Test split, 3 independent random splits, 300 test records. **Every baseline gets the same leave-one-out threshold calibration**, so the comparison is fair rather than "tuned method vs. default baselines".

| Method | Params | Count MAE ↓ | Bias | F1 ↑ | mAP50 ↑ |
|---|---:|---:|---:|---:|---:|
| **Proposed** | **2.6 M** | **1.473** | **−0.047** | **0.932** | **0.856** |
| YOLOv11n (calibrated) | 2.6 M | 1.877 | −0.130 | 0.921 | 0.833 |
| Mask R-CNN (calibrated) | 43.9 M | 2.193 | −0.753 | 0.903 | 0.783 |
| Faster R-CNN (calibrated) | 41.3 M | 2.443 | −0.823 | 0.891 | 0.742 |
| YOLOv11n (default conf 0.25) | 2.6 M | 3.653 | +3.433 | 0.899 | 0.868 |

- Count error falls from 1.877 to **1.473 grains per image** against the same detector, and the model is about **16× smaller** than Mask R-CNN.
- The gain holds under a **bootstrap clustered by source photograph** (the 300 test records come from 209 photos): Proposed − YOLOv11n = −0.403, 95% CI [−0.564, −0.240].
- **Ablation:** re-scoring with the detector score alone gives MAE 1.823. The geometric features carry real signal, so this isn't just a tuned threshold.

![count scatter](paper/figures/fig5_count_scatter.png)
![ablation](paper/figures/fig8_ablation.png)

## Things I was careful about

- **No test leakage.** All calibrated constants (re-scorer, merge radius, threshold) are fitted on validation. Splits were audited so no source photograph spans train and test.
- **Fair baselines.** Default operating points are reported separately (lower row above), not used to flatter the comparison.
- **Honest uncertainty.** Repeated images across splits are clustered in the bootstrap instead of treated as independent.
- **Session robustness.** Re-fitting the three stages on validation images from a *different* imaging session costs only 9% of the margin (`block_disjoint_v21.py`).
- Every number in the paper is read from a CSV in [`results/`](results/), never retyped.

## Repository layout

```
src/
  build_clean_v4.py, verify_dataset_v4.py, resplit_v4.py   dataset build, audit, 3 seeded splits
  export_bbox_dataset.py, crop_grids_only.py              LabelMe circles -> YOLO boxes, grid cropping
  train_yolo_detect.py, infer_yolo_detect.py              YOLOv11n training / wide-open inference
  train_maskrcnn.py, train_detectron2.py, infer_*.py      Detectron2 baselines
  rescore_v4.py                                           features + logistic re-scorer
  squeeze_yolo_v11.py                                     centre-distance merging (centre_nms)
  circle_pipeline_v4.py                                   leave-one-out counting threshold
  matched_f1_v4.py                                        IoU-matched precision / recall / F1
  reviewer_fixes_v15.py, reviewer_round*_v18-v23.py       fair table, clustered bootstrap, ablations
  block_disjoint_v21.py, robustness_newsession_v25.py     session-level robustness
  bench_speed_v14.py                                      end-to-end timing per stage
  build_figs.py                                           paper figures
scripts/        Windows .bat runners: prepare data -> train -> infer -> benchmark / robustness
results/        the CSVs every table in the paper is generated from
results/stats/  per-experiment outputs (stats_v14-v26): clustered bootstrap, stage ablation,
                merge-radius sweep, per-class metrics, session-disjoint calibration,
                selection-bias check, new-session robustness, per-image counts
paper/tables/   LaTeX tables
paper/figures/  figures
```

## Running it

Python 3.10+, `ultralytics`, `detectron2` (baselines only), `pycocotools`, `numpy`, `scipy`, `scikit-learn`, `opencv-python`.

```bash
python src/train_yolo_detect.py --data <bbox_data>/yolo/dataset.yaml --imgsz 1024
python src/infer_yolo_detect.py ...            # conf 0.05, saves the full ranked list
python src/reviewer_fixes_v15.py fair          # every method through the same calibration
python src/reviewer_fixes_v15.py bootstrap     # clustered bootstrap
```

The scripts were written for my lab machine, and a few still contain absolute Windows paths for data and model folders. Adjust them to your layout.

## Data

The images and annotations belong to the plant laboratory and are not included. The repository holds the code, the result CSVs and figures. Training weights are available on request.

## Citation

```
K. Jaitiangkit, S. Phumeechanya and P. Sermwuthisarn, "Validation-Calibrated Selection for Counting Overlapping
Tomato Pollen on Hemocytometer Images," in Proc. ACDSA 2027, IEEE.
```
