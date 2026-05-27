from ultralytics import YOLO
import cv2
import os

class PhoneDetector:
    def __init__(self):
        model_path = 'datasets/phone-detection/weights/best.pt'
        if os.path.exists(model_path):
            self.model = YOLO(model_path)
            print("✅ Loaded trained Phone Detection model")
        else:
            self.model = YOLO('yolov8m.pt')
            print("⚠️ Using pretrained model for Phone Detection")
        
        self.phone_confidence = 0
        
    def detect(self, frame):
        results = self.model(frame, conf=0.5)
        
        phone_detected = False
        phone_confidence = 0
        
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf)
                phone_detected = True
                phone_confidence = max(phone_confidence, confidence)
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"Phone {confidence:.2f}", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        return {
            'phone_detected': phone_detected,
            'phone_confidence': phone_confidence
        }


class SmokingDetector:
    def __init__(self):
        model_path = 'datasets/smoking-detection/weights/best.pt'
        if os.path.exists(model_path):
            self.model = YOLO(model_path)
            print("✅ Loaded trained Smoking Detection model")
        else:
            self.model = YOLO('yolov8m.pt')
            print("⚠️ Using pretrained model for Smoking Detection")
    
    def detect(self, frame):
        results = self.model(frame, conf=0.5)
        
        smoking_detected = False
        smoking_confidence = 0
        detections = 0
        
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf)
                smoking_detected = True
                smoking_confidence = max(smoking_confidence, confidence)
                detections += 1
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, f"Smoking {confidence:.2f}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
        
        return {
            'smoking_detected': smoking_detected,
            'smoking_confidence': smoking_confidence,
            'detection_count': detections
        }


class SeatbeltDetector:
    def __init__(self):
        model_path = 'datasets/seatbelt-detection/weights/best.pt'
        if os.path.exists(model_path):
            self.model = YOLO(model_path)
            print("✅ Loaded trained Seatbelt Detection model")
        else:
            self.model = YOLO('yolov8m.pt')
            print("⚠️ Using pretrained model for Seatbelt Detection")
    
    def detect(self, frame):
        results = self.model(frame, conf=0.5)
        
        seatbelt_detected = False
        seatbelt_confidence = 0
        not_wearing = False
        
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls)
                confidence = float(box.conf)
                
                if cls_id == 0:
                    seatbelt_detected = True
                    seatbelt_confidence = max(seatbelt_confidence, confidence)
                else:
                    not_wearing = True
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = (0, 255, 0) if seatbelt_detected else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        return {
            'seatbelt_detected': seatbelt_detected,
            'seatbelt_confidence': seatbelt_confidence,
            'not_wearing': not_wearing
        }