import os
import shutil
import random
from pathlib import Path

# Source dataset
source_dir = "datasets/mrleyedataset"
output_dir = "datasets/drowsiness-classification"

# Create YOLO structure
os.makedirs(f"{output_dir}/train/open_eyes", exist_ok=True)
os.makedirs(f"{output_dir}/train/closed_eyes", exist_ok=True)
os.makedirs(f"{output_dir}/val/open_eyes", exist_ok=True)
os.makedirs(f"{output_dir}/val/closed_eyes", exist_ok=True)

# Get all image files
open_eyes_path = os.path.join(source_dir, "Open-Eyes")
closed_eyes_path = os.path.join(source_dir, "Close-Eyes")

open_eyes_files = []
closed_eyes_files = []

if os.path.exists(open_eyes_path):
    open_eyes_files = [f for f in os.listdir(open_eyes_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Found {len(open_eyes_files)} Open Eyes images")

if os.path.exists(closed_eyes_path):
    closed_eyes_files = [f for f in os.listdir(closed_eyes_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Found {len(closed_eyes_files)} Closed Eyes images")

# Split: 80% train, 20% validation
train_ratio = 0.8

# Open Eyes
random.shuffle(open_eyes_files)
split_idx = int(len(open_eyes_files) * train_ratio)

for img in open_eyes_files[:split_idx]:
    src = os.path.join(open_eyes_path, img)
    dst = os.path.join(output_dir, "train/open_eyes", img)
    shutil.copy(src, dst)
    print(f"Copying train: {img}")

for img in open_eyes_files[split_idx:]:
    src = os.path.join(open_eyes_path, img)
    dst = os.path.join(output_dir, "val/open_eyes", img)
    shutil.copy(src, dst)
    print(f"Copying val: {img}")

# Closed Eyes
random.shuffle(closed_eyes_files)
split_idx = int(len(closed_eyes_files) * train_ratio)

for img in closed_eyes_files[:split_idx]:
    src = os.path.join(closed_eyes_path, img)
    dst = os.path.join(output_dir, "train/closed_eyes", img)
    shutil.copy(src, dst)
    print(f"Copying train: {img}")

for img in closed_eyes_files[split_idx:]:
    src = os.path.join(closed_eyes_path, img)
    dst = os.path.join(output_dir, "val/closed_eyes", img)
    shutil.copy(src, dst)
    print(f"Copying val: {img}")

print("\n✅ Dataset prepared at: datasets/drowsiness-classification/")
print(f"Train Open: {len(os.listdir(f'{output_dir}/train/open_eyes'))}")
print(f"Train Closed: {len(os.listdir(f'{output_dir}/train/closed_eyes'))}")
print(f"Val Open: {len(os.listdir(f'{output_dir}/val/open_eyes'))}")
print(f"Val Closed: {len(os.listdir(f'{output_dir}/val/closed_eyes'))}")