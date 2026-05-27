import os
from ultralytics import YOLO
import torch

print("GPU Info:")
print(f"GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

device = 0 if torch.cuda.is_available() else 'cpu'

print("="*60)
print("TRAINING DROWSINESS CLASSIFICATION MODEL")
print("="*60 + "\n")

model = YOLO('yolov8n-cls.pt')

results = model.train(
    data='datasets/drowsiness-classification-small',
    epochs=50,
    imgsz=224,
    batch=32 if device == 0 else 8,
    device=device,
    project='runs/classify/drowsiness',
    name='train',
    patience=15,
    save=True,
    verbose=True,
    workers=0
)

print("\n" + "="*60)
print("✅ TRAINING COMPLETE!")
print("="*60)

best_model_path = 'runs/classify/drowsiness/train/weights/best.pt'

if os.path.exists(best_model_path):
    os.makedirs('datasets/drowsiness-classification/weights', exist_ok=True)
    import shutil
    shutil.copy(best_model_path, 'datasets/drowsiness-classification/weights/best.pt')
    print(f"\n✅ Model saved to: datasets/drowsiness-classification/weights/best.pt")
else:
    print("❌ Model training failed")