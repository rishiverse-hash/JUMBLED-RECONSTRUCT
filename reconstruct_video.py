#!/usr/bin/env python3
"""
reconstruct_video.py

Advanced pipeline to reconstruct a jumbled single-shot video using deep visual
features extracted from a pretrained ResNet50 model.

Requirements: Python 3.8+, torch, torchvision, opencv-python, numpy, tqdm, scipy

Usage:
    python reconstruct_video.py --input jumbled_video.mp4 --output output.mp4

Outputs:
 - output.mp4 (1080p, 60fps) by default
 - execution_time_log.txt appended with runtime
"""

import argparse
import os
import time
from collections import deque

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torchvision import models
from tqdm import tqdm


def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # convert BGR to RGB
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def build_model(device):
    # Use ResNet50 pretrained and take features from avgpool layer
    model = models.resnet50(pretrained=True)
    modules = list(model.children())[:-1]  # remove final fc
    model = torch.nn.Sequential(*modules)
    model.eval()
    model.to(device)
    return model


def get_transform():
    return T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225])
    ])


def extract_features(frames, model, device, batch_size=32):
    transform = get_transform()
    feats = []
    n = len(frames)
    with torch.no_grad():
        for i in tqdm(range(0, n, batch_size), desc="Extracting features"):
            batch = frames[i:i + batch_size]
            tensors = torch.stack([transform(f) for f in batch]).to(device)
            out = model(tensors)  # shape (B, 2048, 1, 1)
            out = out.view(out.size(0), -1)  # (B, 2048)
            out = out.cpu().numpy()
            feats.append(out)
    feats = np.vstack(feats)
    # L2 normalize
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-10
    feats = feats / norms
    return feats


def build_similarity_matrix(feats):
    # Cosine similarity = dot product for normalized features
    S = feats @ feats.T
    np.fill_diagonal(S, -np.inf)  # prevent self-match
    return S


def greedy_chain_order(S):
    """
    Build an ordering using a greedy chaining algorithm:
    1. Pick the most similar pair (i,j) => start deque [i, j]
    2. Repeatedly attach the unused frame that best matches either left or right end
    """
    n = S.shape[0]
    used = np.zeros(n, dtype=bool)
    idx = np.unravel_index(np.argmax(S), S.shape)
    left, right = int(idx[0]), int(idx[1])
    order = deque([left, right])
    used[left] = True
    used[right] = True

    for _ in range(n - 2):
        L = order[0]
        R = order[-1]
        candidates = np.where(~used)[0]
        if candidates.size == 0:
            break
        sim_left_vals = S[candidates, L]
        sim_right_vals = S[R, candidates]
        max_left_idx = np.argmax(sim_left_vals)
        max_right_idx = np.argmax(sim_right_vals)
        best_left = candidates[max_left_idx]
        best_right = candidates[max_right_idx]
        if sim_left_vals[max_left_idx] >= sim_right_vals[max_right_idx]:
            order.appendleft(int(best_left))
            used[best_left] = True
        else:
            order.append(int(best_right))
            used[best_right] = True
    return list(order)


def write_video(frames_rgb, order, out_path, fps=60, width=1920, height=1080):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to open VideoWriter")
    for idx in order:
        frame = frames_rgb[idx]
        frame_resized = cv2.resize(frame, (width, height))
        bgr = cv2.cvtColor(frame_resized, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Path to jumbled video")
    parser.add_argument("--output", "-o", default="output.mp4", help="Output reconstructed video")
    parser.add_argument("--fps", type=int, default=60, help="Output fps (default 60)")
    parser.add_argument("--width", type=int, default=1920, help="Output width (default 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Output height (default 1080)")
    args = parser.parse_args()

    start_time = time.time()

    print("Loading frames...")
    frames = extract_frames(args.input)
    n = len(frames)
    print(f"Extracted {n} frames")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    print("Building model...")
    model = build_model(device)

    feats = extract_features(frames, model, device, batch_size=16)
    print("Computing similarity...")
    S = build_similarity_matrix(feats)

    print("Computing order...")
    order = greedy_chain_order(S)

    print("Writing output video...")
    write_video(frames, order, args.output, fps=args.fps, width=args.width, height=args.height)

    elapsed = time.time() - start_time
    print(f"Reconstruction finished in {elapsed:.2f} seconds")

    with open("execution_time_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tinput:{args.input}\toutput:{args.output}\tframes:{n}\telapsed:{elapsed:.2f}s\n")


if __name__ == "__main__":
    main()
