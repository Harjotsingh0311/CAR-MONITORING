from roboflow import Roboflow
import os

# Create datasets folder if not exists
os.makedirs("datasets", exist_ok=True)

print("Setting up Roboflow API...")
print("Go to: https://roboflow.com/settings/api")
print("Copy your API key and paste below:")

api_key = input("Enter your Roboflow API key: ").strip()

if not api_key:
    print("No API key provided. Exiting.")
    exit()

rf = Roboflow(api_key=api_key)

# Search for specific datasets
print("\nSearching for datasets...")
print("Downloading phone detection dataset...")

try:
    project = rf.workspace().project("phone-detection-x1y2z")
    version = project.version(1)
    dataset = version.download("yolov8", location="datasets/phone-detection")
    print(f"✓ Phone detection downloaded")
except Exception as e:
    print(f"✗ Phone detection failed: {e}")

print("\nDataset download complete!")
