import streamlit as st
import cv2
import numpy as np
from main_detector import MainDetectionPipeline
from PIL import Image
import time

st.set_page_config(
    page_title="Driver Monitoring System",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .metric-box {
        background-color: #0e1117;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .high-risk { color: #ff0000; font-size: 2em; font-weight: bold; }
    .medium-risk { color: #ff9500; font-size: 2em; font-weight: bold; }
    .low-risk { color: #00ff00; font-size: 2em; font-weight: bold; }
    .critical { background-color: #8b0000; color: white; padding: 15px; border-radius: 5px; }
    </style>
    """, unsafe_allow_html=True)

st.title("🚗 AI-Powered Driver Monitoring & Fatigue Detection System")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Status", "🟢 ACTIVE", "Ready")
with col2:
    st.metric("Models", "4/4", "Loaded")
with col3:
    st.metric("GPU", "RTX 3050", "Ready")
with col4:
    st.metric("FPS", "30+", "Target")

sidebar = st.sidebar
sidebar.header("⚙️ Settings")

mode = sidebar.radio("Mode", ["🎥 Live Webcam", "📸 Upload Image", "📹 Upload Video"])

drowsy_threshold = sidebar.slider("Drowsiness Threshold", 0.1, 0.3, 0.15, step=0.01)
phone_threshold = sidebar.slider("Phone Detection Threshold", 0.3, 0.9, 0.5, step=0.1)
risk_alert_threshold = sidebar.slider("Risk Alert Level", 0, 100, 40)

if mode == "🎥 Live Webcam":
    st.header("📹 Live Camera Feed")
    
    col_start, col_stop = st.columns(2)
    
    with col_start:
        start_camera = st.button("▶️ START DETECTION", key="start", help="Begin real-time monitoring")
    with col_stop:
        stop_camera = st.button("⏹️ STOP DETECTION", key="stop", help="Stop monitoring")
    
    frame_placeholder = st.empty()
    
    col_metrics1, col_metrics2, col_metrics3, col_metrics4 = st.columns(4)
    col_status1, col_status2, col_status3, col_status4 = st.columns(4)
    
    if start_camera:
        pipeline = MainDetectionPipeline()
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("❌ Cannot access webcam. Check permissions.")
        else:
            st.success("✅ Camera started! Press STOP to stop.")
            
            frame_count = 0
            start_time = time.time()
            
            while start_camera and not stop_camera:
                ret, frame = cap.read()
                
                if not ret:
                    st.error("Failed to read from camera")
                    break
                
                frame = cv2.resize(frame, (1280, 720))
                
                processed_frame, results, risk_assessment = pipeline.process_frame(frame)
                
                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, use_column_width=True)
                
                with col_metrics1:
                    risk_color = "🔴" if risk_assessment['risk_level'] == 'CRITICAL' else "🟠" if risk_assessment['risk_level'] == 'HIGH' else "🟡" if risk_assessment['risk_level'] == 'MEDIUM' else "🟢"
                    st.metric("Risk Level", f"{risk_color} {risk_assessment['risk_level']}", f"{risk_assessment['risk_score']}/100")
                
                with col_metrics2:
                    drowsy_text = "🚨 DROWSY" if results['drowsiness']['is_drowsy'] else "✅ ALERT"
                    st.metric("Status", drowsy_text, f"{results['drowsiness']['drowsy_level']}%")
                
                with col_metrics3:
                    phone_text = "📱 DETECTED" if results['phone']['phone_detected'] else "✅ SAFE"
                    st.metric("Phone", phone_text, f"{results['phone']['phone_confidence']:.2f}")
                
                with col_metrics4:
                    seatbelt_text = "⚠️ NO" if results['seatbelt']['not_wearing'] else "✅ YES"
                    st.metric("Seatbelt", seatbelt_text)
                
                if results['drowsiness']['is_drowsy']:
                    with col_status1:
                        st.error(f"Drowsiness: {results['drowsiness']['drowsy_level']}%")
                
                if results['phone']['phone_detected']:
                    with col_status2:
                        st.warning(f"Phone: {results['phone']['phone_confidence']:.2f}")
                
                if results['smoking']['smoking_detected']:
                    with col_status3:
                        st.warning(f"Smoking Detected")
                
                if results['seatbelt']['not_wearing']:
                    with col_status4:
                        st.error("⚠️ NO SEATBELT!")
                
                if risk_assessment['risk_factors']:
                    st.warning(f"🚨 ALERTS: {', '.join(risk_assessment['risk_factors'])}")
                
                frame_count += 1
                
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    st.caption(f"⏱️ FPS: {fps:.1f} | Frames: {frame_count}")
                
                time.sleep(0.01)
            
            cap.release()
            pipeline.release()
            st.info("Detection stopped")

elif mode == "📸 Upload Image":
    st.header("Upload Image for Analysis")
    
    uploaded_file = st.file_uploader("Choose image", type=["jpg", "jpeg", "png", "bmp"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        if len(image_np.shape) == 3 and image_np.shape[2] == 3:
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        
        pipeline = MainDetectionPipeline()
        processed_frame, results, risk_assessment = pipeline.process_frame(image_bgr)
        
        col_img1, col_img2 = st.columns(2)
        
        with col_img1:
            st.subheader("Original")
            st.image(image, use_column_width=True)
        
        with col_img2:
            st.subheader("Analysis")
            processed_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            st.image(processed_rgb, use_column_width=True)
        
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        
        with col_m1:
            st.metric("Risk", risk_assessment['risk_level'], f"{risk_assessment['risk_score']}/100")
        with col_m2:
            st.metric("Drowsy", "YES" if results['drowsiness']['is_drowsy'] else "NO")
        with col_m3:
            st.metric("Phone", "YES" if results['phone']['phone_detected'] else "NO")
        with col_m4:
            st.metric("Seatbelt", "YES" if results['seatbelt']['seatbelt_detected'] else "NO")
        
        pipeline.release()

elif mode == "📹 Upload Video":
    st.header("Upload Video for Analysis")
    
    uploaded_video = st.file_uploader("Choose video", type=["mp4", "avi", "mov"])
    
    if uploaded_video is not None:
        with open("temp_video.mp4", "wb") as f:
            f.write(uploaded_video.getbuffer())
        
        cap = cv2.VideoCapture("temp_video.mp4")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        pipeline = MainDetectionPipeline()
        
        progress = st.progress(0)
        frame_placeholder = st.empty()
        stats = st.empty()
        
        frame_count = 0
        all_results = []
        
        with st.spinner("Processing video..."):
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                frame = cv2.resize(frame, (1024, 576))
                processed_frame, results, risk_assessment = pipeline.process_frame(frame)
                all_results.append(risk_assessment)
                
                if frame_count % 15 == 0:
                    frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, use_column_width=True)
                    
                    with stats.container():
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Frame", f"{frame_count}/{total_frames}")
                        c2.metric("Risk", risk_assessment['risk_level'])
                        c3.metric("Score", f"{risk_assessment['risk_score']}/100")
                
                frame_count += 1
                progress.progress(min(frame_count / total_frames, 1.0))
        
        cap.release()
        pipeline.release()
        
        st.success("✅ Video analysis complete!")
        
        avg_risk = sum(r['risk_score'] for r in all_results) / len(all_results)
        st.metric("Average Risk Score", f"{avg_risk:.1f}/100")

st.markdown("---")
st.subheader("System Info")
col_info1, col_info2, col_info3 = st.columns(3)

with col_info1:
    st.write("**Drowsiness Detection**")
    st.write("MediaPipe Eye Tracking")
    st.write("EAR Algorithm")

with col_info2:
    st.write("**Object Detection**")
    st.write("YOLOv8 Nano")
    st.write("416px Resolution")

with col_info3:
    st.write("**Alert System**")
    st.write("Real-time Alerts")
    st.write("Multi-threaded")