import cv2
import numpy as np
from drowsiness_detector import DrowsinessDetector
from object_detectors import PhoneDetector, SmokingDetector, SeatbeltDetector
from alerts import AlertSystem
import time

class MainDetectionPipeline:
    def __init__(self):
        self.drowsiness_detector = DrowsinessDetector()
        self.phone_detector = PhoneDetector()
        self.smoking_detector = SmokingDetector()
        self.seatbelt_detector = SeatbeltDetector()
        self.alert_system = AlertSystem()
        
        self.drowsy_threshold = 0.15
        self.phone_threshold = 0.5
        self.smoking_threshold = 0.5
        
        self.alert_cooldown = {}
        self.alert_interval = 5
    
    def should_alert(self, alert_type):
        current_time = time.time()
        last_alert = self.alert_cooldown.get(alert_type, 0)
        
        if current_time - last_alert >= self.alert_interval:
            self.alert_cooldown[alert_type] = current_time
            return True
        return False
    
    def calculate_risk_score(self, results):
        risk_score = 0
        risk_factors = []
        
        if results['drowsiness']['is_drowsy']:
            risk_score += 40
            risk_factors.append('Drowsiness')
            if self.should_alert('drowsiness'):
                self.alert_system.trigger_alert('drowsiness', results['drowsiness']['drowsy_level'])
        
        if results['phone']['phone_detected']:
            risk_score += 30
            risk_factors.append('Phone Usage')
            if self.should_alert('phone'):
                self.alert_system.trigger_alert('phone', results['phone']['phone_confidence'])
        
        if results['smoking']['smoking_detected']:
            risk_score += 20
            risk_factors.append('Smoking')
            if self.should_alert('smoking'):
                self.alert_system.trigger_alert('smoking', results['smoking']['smoking_confidence'])
        
        if results['seatbelt']['not_wearing']:
            risk_score += 25
            risk_factors.append('No Seatbelt')
            if self.should_alert('seatbelt'):
                self.alert_system.trigger_alert('no_seatbelt', 0.9)
        
        risk_level = 'LOW'
        if risk_score >= 60:
            risk_level = 'CRITICAL'
        elif risk_score >= 40:
            risk_level = 'HIGH'
        elif risk_score >= 20:
            risk_level = 'MEDIUM'
        
        return {
            'risk_score': min(risk_score, 100),
            'risk_level': risk_level,
            'risk_factors': risk_factors
        }
    
    def process_frame(self, frame):
        results = {
            'drowsiness': self.drowsiness_detector.detect(frame),
            'phone': self.phone_detector.detect(frame),
            'smoking': self.smoking_detector.detect(frame),
            'seatbelt': self.seatbelt_detector.detect(frame)
        }
        
        risk_assessment = self.calculate_risk_score(results)
        
        h, w = frame.shape[:2]
        
        y_offset = 30
        cv2.putText(frame, f"Risk Level: {risk_assessment['risk_level']}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        y_offset += 40
        
        cv2.putText(frame, f"Risk Score: {risk_assessment['risk_score']}/100", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 35
        
        if results['drowsiness']['is_drowsy']:
            cv2.putText(frame, f"Drowsy: {results['drowsiness']['drowsy_level']}%", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_offset += 30
        
        if results['phone']['phone_detected']:
            cv2.putText(frame, f"Phone: {results['phone']['phone_confidence']:.2f}", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_offset += 30
        
        if results['smoking']['smoking_detected']:
            cv2.putText(frame, f"Smoking Detected", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            y_offset += 30
        
        if results['seatbelt']['not_wearing']:
            cv2.putText(frame, "NO SEATBELT!", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        return frame, results, risk_assessment
    
    def release(self):
        self.drowsiness_detector.release()