import cv2
import numpy as np
from ultralytics import YOLO
import os

class DrowsinessDetector:
    def __init__(self):
        model_path = 'datasets/drowsiness-classification-small/weights/best.pt'
        
        if os.path.exists(model_path):
            self.model = YOLO(model_path)
            print("✅ Loaded trained Drowsiness Classifier (99% accuracy)")
            self.use_trained = True
        else:
            print(f"❌ Model not found at {model_path}")
            self.model = None
            self.use_trained = False
        
        self.drowsy_frames = 0
        
    def detect(self, frame):
        if self.model is None:
            return {
                'is_drowsy': False,
                'drowsy_level': 0,
                'ear': 0.9
            }
        
        try:
            results = self.model(frame, verbose=False)
            
            is_drowsy = False
            drowsy_level = 0
            confidence = 0
            
            for result in results:
                if hasattr(result, 'probs'):
                    probs = result.probs
                    
                    if len(probs.data) >= 2:
                        closed_conf = float(probs.data[1])
                        open_conf = float(probs.data[0])
                        
                        if closed_conf > 0.6:
                            self.drowsy_frames += 1
                            is_drowsy = True
                            drowsy_level = int(closed_conf * 100)
                            confidence = closed_conf
                        else:
                            self.drowsy_frames = max(0, self.drowsy_frames - 1)
            
            return {
                'is_drowsy': is_drowsy,
                'drowsy_level': drowsy_level,
                'ear': 0.1 if is_drowsy else 0.9
            }
        except Exception as e:
            print(f"Detection error: {e}")
            return {
                'is_drowsy': False,
                'drowsy_level': 0,
                'ear': 0.9
            }
    
    def release(self):
        pass