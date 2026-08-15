# Model weights

Round 1 ships a runnable bicubic baseline and the training/model code. No trained challenge checkpoint is claimed yet.

After training, place the selected checkpoint at `weights/best.pt`. The standalone evaluator will load that path by default when called with `--method model`.

If the file is too large for normal Git, publish it with Git LFS or an immutable Hugging Face release and record the checksum here.
