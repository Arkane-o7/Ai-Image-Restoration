# AI Image Restoration for Semiconductor Inspection

Fast, pixel-faithful restoration of degraded grayscale inspection images affected by speckle noise, additive Gaussian noise, blur/downsampling, and 2x spatial-resolution loss.

![Arkane-o7 grain-gradient visual identity](submission/assets/brand-gradient-dark-v1.png)

> Original Arkane-o7 visual identity. No explanatory visual from the supplied problem deck is reused.

## Visual identity

The Round-1 deck uses a two-background brand system: a dark indigo-violet-coral grain gradient for thesis slides and a light pearl-lavender-coral companion for evidence slides. The supplied KLA deck contributes only the official organizer wordmark and inherited text structure—not its photographs, charts, example images, diagrams, or icons.

This repository is the Round-1 implementation package for the KLA SemiCon AI Hackathon problem statement. It contains a runnable bicubic reference baseline, a lightweight NAFNet-inspired x2 restoration model, training code, dataset auditing, metric utilities, and the standalone inference entry point that will later load the selected trained checkpoint.

> **Current status:** the software scaffold and bicubic baseline are runnable. Challenge-trained weights and benchmark scores are deliberately not claimed until the paired KLA dataset is available and evaluated on a source-held-out split.

## Why this design

Semiconductor inspection rewards fidelity, not plausible-looking hallucination. The proposed network therefore predicts a small residual over a deterministic bicubic x2 skip and is trained with pixel, structural, and edge losses. It avoids adversarial or diffusion inference in the scored path.

```mermaid
flowchart LR
    A[Degraded grayscale LR] --> B[Low-resolution feature stem]
    B --> C[NAF-style restoration blocks]
    C --> D[PixelShuffle x2]
    A --> E[Bicubic x2 skip]
    D --> F[Residual merge]
    E --> F
    F --> G[Restored grayscale HR]
```

The input is never clipped to `[0, 1]`; noisy low-resolution pixels may legitimately exceed the ground-truth range. Only saved predictions are clipped to the required output range.

## Repository map

```text
evaluate.py                 Standalone directory-to-directory inference CLI
train.py                    Reproducible paired-image training entry point
score.py                    PSNR/SSIM evaluation against a ground-truth folder
configs/baseline.yaml       Initial model and training configuration
restoration/model.py        Lightweight residual x2 restoration network
restoration/dataset.py      Paired grayscale dataset and aligned crop logic
restoration/degradation.py  Random-order synthetic degradation replay
restoration/losses.py       Charbonnier, MS-SSIM and gradient losses
restoration/io.py           Range-safe grayscale image loading and saving
scripts/audit_dataset.py    Pair, dimension, dtype and intensity-range audit
tests/                      Smoke and shape-contract tests
submission/                 Round-1 deck and later PDF export
```

## Installation

Python 3.10+ is recommended. Install a PyTorch build compatible with the target CUDA driver first, then install the remaining dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Select the correct CUDA command from https://pytorch.org/get-started/locally/
python -m pip install torch
python -m pip install -r requirements.txt
```

For inference-only environments:

```bash
python -m pip install -r requirements-inference.txt
```

The final submission will replace these bounded dependency specifications with a tested `pip freeze` snapshot from the benchmark environment.

## Expected dataset layout

```text
data/train/
├── degraded/
│   ├── sample_001.tif
│   └── sample_002.png
└── ground_truth/
    ├── sample_001.tif
    └── sample_002.png
```

Pairs are matched by filename stem. Each ground-truth image must be exactly twice the degraded image's width and height.

Before training, audit the data:

```bash
python scripts/audit_dataset.py --data-root data/train --report audit.json
```

The audit checks pair coverage, image shapes, scale factors, dtypes, intensity percentiles, and the fraction of degraded values outside `[0, 1]`.

## Run the Round-1 baseline

Place grayscale PNG/TIFF images in `examples/input`, then run:

```bash
python evaluate.py \
  --input_dir examples/input \
  --output_dir examples/output \
  --method bicubic
```

The evaluator preserves the input directory structure and writes lossless images. This baseline requires no checkpoint and exists to validate the complete I/O path.

## Run the learned model

After training places the selected checkpoint at `weights/best.pt`:

```bash
python evaluate.py \
  --input_dir /path/to/test_images \
  --output_dir /path/to/restored_images \
  --method model \
  --weights weights/best.pt
```

Useful options:

```text
--device auto|cuda|cpu
--precision auto|fp32|fp16|bf16
--report benchmark.json
```

No source-code edits, dataset-specific absolute paths, or runtime downloads are required.

## Train

```bash
python train.py \
  --train-root data/train \
  --val-root data/validation \
  --config configs/baseline.yaml \
  --output-dir runs/nafnet_x2
```

Training uses aligned paired crops, flips/90-degree rotations, AdamW, automatic mixed precision on CUDA, and a composite loss:

```text
L = 1.0 * Charbonnier + 0.20 * (1 - MS-SSIM) + 0.05 * gradient loss
```

The coefficients are starting values, not final claims. They must be retained only after source-held-out ablation.

## Score restored images

```bash
python score.py \
  --ground-truth-dir data/validation/ground_truth \
  --restored-dir restored_outputs \
  --output metrics.json
```

PSNR uses `data_range=1.0`. SSIM settings and any border shaving must be aligned with the organizer's official evaluator before final submission. LPIPS is intentionally not used as a training objective in the initial baseline because common LPIPS backbones are trained on natural RGB imagery.

## Reproducibility and benchmark hygiene

- Pair splits must be separated by source/wafer/structure family, not random patches from the same image.
- Seeds, configuration, Git commit, checkpoint checksum, package versions, and hardware must be recorded for every final run.
- Batch-1 CUDA timings require warm-up and `torch.cuda.synchronize()` around the measured region.
- Model latency and end-to-end file I/O time should be reported separately.
- Input files are read at native bit depth; per-image min-max normalization is not performed.
- Outputs are lossless and clipped only when serialized.

## Round-1 deliverables

- Public GitHub repository with a runnable baseline and model scaffold.
- Visually polished nine-slide idea deck: [`submission/Arkane-o7_KLA_PS01_v2.pptx`](submission/Arkane-o7_KLA_PS01_v2.pptx).
- Transparent status: no fabricated challenge metrics, hardware claims, or trained weights.

## References

- Chen et al., [Simple Baselines for Image Restoration (NAFNet)](https://arxiv.org/abs/2204.04676), ECCV 2022.
- Liang et al., [SwinIR: Image Restoration Using Swin Transformer](https://arxiv.org/abs/2108.10257), ICCV Workshops 2021.
- Wang et al., [Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data](https://arxiv.org/abs/2107.10833), ICCV Workshops 2021.
