# Two-minute Round-1 demo video

Record a 1080p landscape screen capture. Use your own voice, keep the cursor slow, and show only the repository, terminal, generated images, and three presentation slides. Do not show private tabs, notifications, API keys, or local challenge data.

## Prepare once

```bash
git clone https://github.com/Arkane-o7/Ai-Image-Restoration.git
cd Ai-Image-Restoration
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python scripts/create_demo_pair.py
```

Open these before recording:

1. The GitHub repository README.
2. A terminal in the repository root.
3. `examples/demo/input/demo_degraded.png`.
4. `examples/demo/output/demo_degraded.png` after running inference.
5. Slides 3, 4, and 5 of the presentation.

## Shot list and exact narration

### 0:00–0:15 — Problem and promise

Show Slide 2.

> Semiconductor inspection images can be degraded by speckle noise, Gaussian noise, and two-times resolution loss. Our goal is not to generate a plausible image; it is to restore inspection evidence without inventing defects.

### 0:15–0:38 — Technical idea

Show Slides 3 and 4.

> We propose a compact, single-channel NAF-style network with about two hundred fifteen thousand parameters. It processes features at low resolution, reconstructs once with PixelShuffle, and learns only the residual over a stable bicubic skip. This jointly handles denoising and super-resolution while keeping inference fast.

### 0:38–0:58 — Generalization and innovation

Show Slide 5.

> The training protocol targets out-of-distribution performance. We randomize the order and strength of blur, downsampling, speckle, and Gaussian noise; preserve out-of-range noisy inputs; and split validation by source or structure family instead of leaking nearby patches.

### 0:58–1:28 — Live runnable proof

Show the terminal and run:

```bash
python evaluate.py \
  --input_dir examples/demo/input \
  --output_dir examples/demo/output \
  --method bicubic \
  --bit-depth 8 \
  --report examples/demo/benchmark.json
```

Then show the input and output images side by side.

> This deterministic synthetic example is an I/O smoke test, not a trained-model result. The same standalone command will load our final checkpoint and process every test image without manual edits. The output is exactly twice the input resolution, and the benchmark report records timing.

### 1:28–1:48 — Repository readiness

Scroll the README repository map and commands.

> The public repository already includes training, evaluation, scoring, dataset auditing, range-safe image I/O, tests, configuration, and checkpoint documentation. Reviewers can clone it and reproduce the path from input directory to restored outputs.

### 1:48–2:00 — Close

Show Slide 8.

> Arkane-o7 combines a fidelity-first restoration objective with a lightweight, benchmark-ready implementation. We are ready to train, ablate, and validate on the official KLA pairs in Round 2.

## Recording and upload

- On macOS, press `Shift + Command + 5`, choose **Record Entire Screen**, select your microphone, and record.
- Trim the beginning and end in QuickTime Player. Avoid transitions; clean cuts are enough.
- Export at 1080p. Aim for 1:45–2:00 total runtime and clear speech over background music.
- Upload as an unlisted YouTube video or a view-only Google Drive file.
- Test the link in a private browser window, then add it to Slide 8 and the repository README.

## Thumbnail/title

**Title:** `Arkane-o7 | Fidelity-First Semiconductor Image Restoration`

**Thumbnail text:** `RESTORE SIGNAL. DON'T INVENT IT.`
