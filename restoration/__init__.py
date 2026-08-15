"""Fast, pixel-faithful restoration components for grayscale inspection images.

Submodules are intentionally imported lazily so the bicubic evaluator and data
auditor can run in a lightweight environment before PyTorch is installed.
"""
