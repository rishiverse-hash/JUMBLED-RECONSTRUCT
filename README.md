# Jumbled Frames Reconstruction — Advanced (AI-based)


This repository reconstructs a 5-second jumbled single-shot video (300 frames) using deep
features from a pretrained ResNet50.


## What you get
- `reconstruct_video.py` — main script
- `execution_time_log.txt` — runtime log (appended after each run)
- `algorithm_explanation.md` — short writeup of the approach


## Requirements
- Python 3.8+
- pip packages: torch, torchvision, opencv-python, numpy, tqdm


On macOS with Apple silicon, install PyTorch with MPS support following the official
instructions: https://pytorch.org


Install deps: