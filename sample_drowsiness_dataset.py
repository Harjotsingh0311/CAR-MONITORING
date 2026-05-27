import os
import shutil
import random

source_dir = "datasets/drowsiness-classification"
output_dir = "datasets/drowsiness-classification-small"

# Create structure
os.makedirs(f"{output_dir}/train/open_eyes", exist_ok=True)
os.makedirs(f"{output_dir}/train/closed_eyes", exist_ok=True)
os.makedirs(f"{output_dir}/val/open_eyes", exist_ok=True)
os.makedirs(f"{output_dir}/val/closed_eyes", exist_ok=True)

# Sample 10% of data (faster training, still good)
sample_ratio = 0.1

folders = [
    ("train/open_eyes", f"{output_dir}/train/open_eyes"),
    ("train/closed_eyes", f"{output_dir}/train/closed_eyes"),
    ("val/open_eyes", f"{output_dir}/val/open_eyes"),
    ("val/closed_eyes", f"{output_dir}/val/closed_eyes")
]

for src_folder, dst_folder in folders:
    src_path = os.path.join(source_dir, src_folder)
    files = os.listdir(src_path)
    
    sample_size = int(len(files) * sample_ratio)
    sampled = random.sample(files, sample_size)
    
    for img in sampled:
        shutil.copy(os.path.join(src_path, img), os.path.join(dst_folder, img))
    
    print(f"{src_folder}: {len(files)} → {sample_size}")

print("\n✅ Sampled dataset created at: datasets/drowsiness-classification-small/")