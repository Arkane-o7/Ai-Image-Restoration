# Round-1 submission checklist

Use this list for the 16 August 2026 submission. Round-1 expert evaluation runs from 17–26 August 2026 across innovation, technical approach, feasibility, impact, and scalability.

## Before export

- [ ] Replace the Slide 1 placeholders with team name, member names, roles, college, phone, and email.
- [ ] Confirm the public repository URL opens in a signed-out browser.
- [ ] Run the commands in the README on a clean virtual environment.
- [ ] Keep unmeasured PSNR, SSIM, LPIPS, H100 latency, and training time marked as pending.
- [ ] Add the final video URL to Slide 8 and this repository's README.
- [ ] Close PowerPoint, then use the approved `submission/Arkane-o7_KLA_PS01.pptx` as the final editable source.

## Portal files

- [ ] Export the deck as `Arkane-o7_KLA_PS01.pdf`.
- [ ] Open the exported PDF and inspect all nine slides at 100% zoom.
- [ ] Confirm the PDF contains no instruction slide.
- [ ] Submit the public GitHub URL.
- [ ] Submit the video URL if the portal provides a field.

## Final two-minute verification

```bash
python scripts/create_demo_pair.py
python evaluate.py \
  --input_dir examples/demo/input \
  --output_dir examples/demo/output \
  --method bicubic \
  --bit-depth 8 \
  --report examples/demo/benchmark.json
python -m pytest -q
```

Expected result: one restored PNG is written at twice the input width and height, a JSON timing report is created, and the test suite passes.

## Honest-claim gate

Do not describe the bicubic smoke test as the trained model. Do not add scores that were not produced from the official paired dataset. The strongest Round-1 claim is that the approach is technically specific, lightweight, reproducible, and ready for KLA data.
