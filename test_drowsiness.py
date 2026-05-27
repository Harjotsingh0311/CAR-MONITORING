import cv2
import mediapipe as mp
import numpy as np

print("Initializing MediaPipe...")
try:
    mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
    print("✅ MediaPipe loaded")
except Exception as e:
    print(f"❌ Error: {e}")
    exit()

cap = cv2.VideoCapture(0)

def get_eye_aspect_ratio(landmarks, eye_indices):
    points = np.array([landmarks[i] for i in eye_indices])
    A = np.linalg.norm(points[1] - points[5])
    B = np.linalg.norm(points[2] - points[4])
    C = np.linalg.norm(points[0] - points[3])
    
    if C == 0:
        return 1.0
    ear = (A + B) / (2.0 * C)
    return ear

print("\n🎥 Testing Drowsiness Detection")
print("Close your eyes to test detection")
print("Press 'q' to quit\n")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    h, w, c = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face_mesh.process(frame_rgb)
    
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = [(lm.x * w, lm.y * h) for lm in face_landmarks.landmark]
            
            left_eye_indices = [362, 385, 387, 263, 373, 380]
            right_eye_indices = [33, 160, 158, 133, 153, 144]
            
            left_ear = get_eye_aspect_ratio(landmarks, left_eye_indices)
            right_ear = get_eye_aspect_ratio(landmarks, right_eye_indices)
            
            ear = (left_ear + right_ear) / 2.0
            
            status = "DROWSY 🔴" if ear < 0.18 else "ALERT ✅"
            color = (0, 0, 255) if ear < 0.18 else (0, 255, 0)
            
            cv2.putText(frame, f"EAR: {ear:.3f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
            cv2.putText(frame, status, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
            
            cv2.putText(frame, f"L-EAR: {left_ear:.3f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, f"R-EAR: {right_ear:.3f}", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    else:
        cv2.putText(frame, "NO FACE DETECTED", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, "Move closer to camera", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow("Drowsiness Detection Test", frame)
    
    frame_count += 1
    if frame_count % 30 == 0:
        print(f"Frames processed: {frame_count}")
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()