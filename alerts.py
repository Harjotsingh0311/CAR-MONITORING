import pygame
import numpy as np
from datetime import datetime
import json
import os

class AlertSystem:
    def __init__(self):
        try:
            pygame.mixer.init(
                frequency=22050,
                size=-16,
                channels=1
            )
            self.audio_available = True
            print("✅ Audio system initialized")
        except Exception as e:
            print(f"⚠️ Audio initialization failed: {e}")
            self.audio_available = False
        
        self.alert_log = []
        
        os.makedirs("alerts", exist_ok=True)

    def play_sound(self, sound_type='warning'):
        
        if not self.audio_available:
            return
        
        try:
            frequencies = {
                'warning': 800,
                'critical': 1200,
                'info': 500
            }

            freq = frequencies.get(sound_type, 800)

            sample_rate = 22050
            duration = 0.3

            t = np.linspace(
                0,
                duration,
                int(sample_rate * duration),
                False
            )

            tone = np.sin(freq * 2 * np.pi * t)

            audio = tone * (2**15 - 1) / np.max(np.abs(tone))
            audio = audio.astype(np.int16)

            sound = pygame.sndarray.make_sound(audio)
            sound.play()

        except Exception as e:
            print(f"⚠️ Sound playback failed: {e}")

    def voice_alert(self, message):
        try:
            import pyttsx3
            
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()

        except Exception as e:
            print(f"⚠️ Voice alert failed: {e}")

    def log_alert(self, alert_type, details):

        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': alert_type,
            'details': details
        }

        self.alert_log.append(log_entry)

        try:
            with open('alerts/alert_log.json', 'a') as f:
                f.write(json.dumps(log_entry) + '\n')

        except Exception as e:
            print(f"⚠️ Failed to save alert log: {e}")

    def trigger_alert(self, alert_type, confidence=0):

        self.play_sound('critical')

        self.log_alert(
            alert_type,
            {'confidence': confidence}
        )

        messages = {
            'drowsiness': 'WARNING: Driver is drowsy!',
            'phone': 'WARNING: Phone usage detected!',
            'smoking': 'WARNING: Smoking detected!',
            'no_seatbelt': 'WARNING: No seatbelt detected!'
        }

        if alert_type in messages:
            print(f"🚨 ALERT: {messages[alert_type]}")

    def send_sms(self, phone_number, message):
        print(f"SMS to {phone_number}: {message}")

    def send_telegram(self, chat_id, message):
        print(f"Telegram to {chat_id}: {message}")