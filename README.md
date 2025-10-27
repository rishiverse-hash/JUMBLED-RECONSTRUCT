# Jumbled Frames Reconstruction – Advanced AI-Based Approach

This project is for the Jumbled Frames Reconstruction challenge. The goal is to take a 10-second single-shot video (30 fps) whose frames have been completely shuffled, and rebuild it back into the correct order so it looks like the original continuous clip.

# What the program does
The code reads the input video, extracts all the frames, and uses a already trained deep learning model (ResNet-50) to find how similar the frames are to each other.  
Then it rearranges them in the order that makes the most visual sense, and finally writes out a new video in 1080p at 30 fps that should look as close as possible to the original sequence.

### How to run
Make sure you have Python 3.8+ installed. Then install the required libraries:
```bash
python3 -m pip install --upgrade pip
python3 -m pip install torch torchvision opencv-python numpy tqdm

## After installation run:
python reconstruct_video.py --input jumbled_video.mp4 --output output.mp4 --fps 30 --width 1920 --height 1080

