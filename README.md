# SEG_Semantic_RealTime_STDC1

**Phase 2 item `STDC-Seg` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| STDC-Seg | M01 perception.segmentation | supervised | from_scratch | pass | 0.684 mean over 10 seeds (range 0.603 - 0.723) |

## Method

STDC1 backbone + BiSeNet-style context path (ARM, FFM), two auxiliary heads and the detail head, trained from scratch on FL36_SemSeg. Simplified: detail ground truth at one scale (paper: three strides fused).

Paper: Fan et al., Rethinking BiSeNet for Real-time Semantic Segmentation, CVPR 2021 (arXiv:2104.13188)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| seg_stdc1 | 777 | pass | mIoU37_FL36Seg | 0.696 | 0.475 -> 0.042 | 1.24 | miou36_objects=0.688, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s778 | 778 | pass | mIoU37_FL36Seg | 0.700 | 0.491 -> 0.043 | 1.24 | miou36_objects=0.691, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s779 | 779 | pass | mIoU37_FL36Seg | 0.657 | 0.492 -> 0.043 | 1.25 | miou36_objects=0.648, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s780 | 780 | pass | mIoU37_FL36Seg | 0.720 | 0.467 -> 0.042 | 1.25 | miou36_objects=0.713, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s781 | 781 | pass | mIoU37_FL36Seg | 0.603 | 0.484 -> 0.042 | 1.24 | miou36_objects=0.592, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s782 | 782 | pass | mIoU37_FL36Seg | 0.691 | 0.475 -> 0.042 | 1.25 | miou36_objects=0.682, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s783 | 783 | pass | mIoU37_FL36Seg | 0.678 | 0.483 -> 0.043 | 1.25 | miou36_objects=0.669, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s784 | 784 | pass | mIoU37_FL36Seg | 0.723 | 0.499 -> 0.043 | 1.25 | miou36_objects=0.715, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s785 | 785 | pass | mIoU37_FL36Seg | 0.709 | 0.496 -> 0.042 | 1.25 | miou36_objects=0.701, peak_vram_gb=4.900, params=8580240 |
| seg_stdc1_s786 | 786 | pass | mIoU37_FL36Seg | 0.666 | 0.492 -> 0.041 | 1.25 | miou36_objects=0.657, peak_vram_gb=4.900, params=8580240 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| seg_stdc1_model.pth | seg_stdc1 | `ea3199e9378f6eaf7a38fced3328cbde860e09c2610082e24cfef8919a72a650` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python seg_train.py --model stdc1 --name seg_stdc1 --epochs 30
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
