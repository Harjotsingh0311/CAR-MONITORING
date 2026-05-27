import os
from ultralytics import YOLO
import torch

def train_single_model(model_name, config, device):
    print(f"\n{'='*60}")
    print(f"TRAINING: {model_name.upper()}")
    print(f"Data: {config['data_path']}")
    print(f"Device: {device}")
    print(f"Batch Size: {config['batch']}")
    print(f"Epochs: {config['epochs']}")
    print(f"{'='*60}\n")
    
    if not os.path.exists(config['data_path']):
        print(f"ERROR: Dataset not found at {config['data_path']}")
        print(f"Skipping {model_name}...\n")
        return False
    
    model = YOLO('yolov8n.pt')
    
    try:
        results = model.train(
            data=config['data_path'],
            epochs=config['epochs'],
            imgsz=416,
            batch=config['batch'],
            device=device,
            project=f'runs/detect/{model_name}',
            name='train',
            patience=15,
            save=True,
            verbose=True,
            workers=0
        )
        
        best_model_path = f'runs/detect/{model_name}/train/weights/best.pt'
        
        if os.path.exists(best_model_path):
            print(f"\n✅ {model_name} trained successfully!")
            print(f"Best model saved: {best_model_path}")
            
            os.makedirs(f'datasets/{model_name}/weights', exist_ok=True)
            import shutil
            shutil.copy(best_model_path, f'datasets/{model_name}/weights/best.pt')
            print(f"Model copied to datasets/{model_name}/weights/best.pt")
            return True
        else:
            print(f"\n⚠️ Best model not found for {model_name}")
            return False
    
    except Exception as e:
        print(f"\n❌ Error training {model_name}:")
        print(f"{str(e)}\n")
        return False

if __name__ == '__main__':
    
    print("GPU Info:")
    print(f"GPU Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Training Device: {device}\n")
    
    models_to_train = {
        'phone-detection': {
            'data_path': 'datasets/phone-detection/data.yaml',
            'epochs': 50,
            'batch': 16
        },
        'smoking-detection': {
            'data_path': 'datasets/smoking-detection/data.yaml',
            'epochs': 50,
            'batch': 16
        },
        'seatbelt-detection': {
            'data_path': 'datasets/seatbelt-detection/data.yaml',
            'epochs': 50,
            'batch': 16
        }
    }
    
    print("="*60)
    print("STARTING TRAINING FOR ALL 3 MODELS")
    print("="*60 + "\n")
    
    successful = 0
    
    for model_name, config in models_to_train.items():
        if train_single_model(model_name, config, device):
            successful += 1
        print(f"{'='*60}\n")
    
    print("\n" + "="*60)
    print(f"TRAINING COMPLETE! ({successful}/3 successful)")
    print("="*60)
    print("\nYour trained models are at:")
    print("- datasets/phone-detection/weights/best.pt")
    print("- datasets/smoking-detection/weights/best.pt")
    print("- datasets/seatbelt-detection/weights/best.pt")
    print("\nNext step: Run 'streamlit run app.py' to use them!")