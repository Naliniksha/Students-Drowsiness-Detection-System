import numpy as np
import cv2
import tensorflow as tf
import os
import winsound
from collections import deque
from flask import Flask, render_template, Response, jsonify, request
import threading
import random
import screen_brightness_control as sbc  # For brightness control

app = Flask(__name__)

# Global control flags
running = False
stop_event = threading.Event()
cap = None
drowsiness_detected = False

# Convert .h5 to .keras
def convert_h5_to_keras(h5_path, keras_path):
    if not os.path.exists(keras_path):
        print(f"Converting {h5_path} to {keras_path}...")
        model = tf.keras.models.load_model(h5_path)
        model.save(keras_path)
        print(f"Converted {h5_path} to {keras_path}")
    else:
        print(f"{keras_path} already exists, skipping conversion.")

# Model paths
h5_model_path = "drowsiness_model_checkpoint.h5"
keras_model_path = "drowsiness_model_checkpoint.keras"

convert_h5_to_keras(h5_model_path, keras_model_path)
model = tf.keras.models.load_model(keras_model_path)
print("Model loaded successfully.")

# Class names and constants
class_names = ['Closed_Eyes', 'Open_Eyes', 'no yawn', 'yawn']
IMG_SIZE = (224, 224)
EYE_CONFIDENCE_THRESHOLD = 60.0
YAWN_CONFIDENCE_THRESHOLD = 60.0
CLOSED_EYES_THRESHOLD = 5
YAWN_THRESHOLD = 5
EYE_SMOOTHING_FRAMES = 5
YAWN_SMOOTHING_FRAMES = 3

# Load Haar Cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')
if face_cascade.empty() or eye_cascade.empty():
    print("Error: Could not load cascade classifiers.")
    exit()

# Preprocess frame
def preprocess_frame(frame):
    if frame.size == 0:
        return None
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, IMG_SIZE)
    frame_normalized = frame_resized.astype('float32') / 255.0
    frame_expanded = np.expand_dims(frame_normalized, axis=0)
    return frame_expanded

# Function to adjust display brightness
def adjust_display_brightness(drowsy):
    try:
        if drowsy:
            sbc.set_brightness(80)  # Brighten when drowsy
            print("Brightness increased to 80% due to drowsiness.")
        else:
            sbc.set_brightness(50)  # Normal when awake
            print("Brightness returned to 50%, user is alert.")
    except Exception as e:
        print(f"Error adjusting brightness: {e}")

# Video feed generator
def generate_frames():
    global running, cap, drowsiness_detected
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Starting real-time drowsiness detection.")

    closed_eyes_counter = 0
    yawn_counter = 0
    alert_triggered = False
    eye_pred_buffer = deque(maxlen=EYE_SMOOTHING_FRAMES)
    yawn_pred_buffer = deque(maxlen=YAWN_SMOOTHING_FRAMES)
    closed_eyes_streak = 0
    previous_drowsiness_state = False  # Track previous state

    while not stop_event.is_set():
        if not running:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Press Start to Begin Detection", (50, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            continue

        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

        input_frame = preprocess_frame(frame)
        face_detected = False
        eyes_detected = False
        yawn_detected = False

        eye_class = 'Unknown'
        eye_conf = 0
        yawn_class = 'no yawn'
        yawn_conf = 0

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            face_gray = gray[y:y+h, x:x+w]
            face_crop = face[int(h*0.1):int(h*0.9), int(w*0.1):int(w*0.9)]
            if face_crop.size > 0:
                input_frame = preprocess_frame(face_crop)
                face_detected = True
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            eyes = eye_cascade.detectMultiScale(face_gray, scaleFactor=1.05, minNeighbors=2, minSize=(30, 30))
            for (ex, ey, ew, eh) in eyes:
                eye_region = face[ey:ey+eh, ex:ex+ew]
                eye_input = preprocess_frame(eye_region)
                if eye_input is not None:
                    eye_pred = model.predict(eye_input, verbose=0)[0]
                    eye_pred_buffer.append(eye_pred[:2])
                    if len(eye_pred_buffer) == EYE_SMOOTHING_FRAMES:
                        avg_eye_pred = np.mean(eye_pred_buffer, axis=0)
                        eye_class_idx = np.argmax(avg_eye_pred)
                        eye_class = class_names[eye_class_idx]
                        eye_conf = avg_eye_pred[eye_class_idx] * 100
                        eyes_detected = True
                        if eye_class == 'Closed_Eyes' and eye_conf > EYE_CONFIDENCE_THRESHOLD:
                            closed_eyes_streak += 1
                            if closed_eyes_streak > 10:
                                eye_pred_buffer.clear()
                                closed_eyes_streak = 0
                                print("Resetting eye buffer due to prolonged Closed_Eyes detection.")
                        else:
                            closed_eyes_streak = 0
                    cv2.rectangle(face, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
                break
            break

        face_predictions = model.predict(input_frame, verbose=0)[0]
        yawn_pred_buffer.append(face_predictions[2:])
        if len(yawn_pred_buffer) == YAWN_SMOOTHING_FRAMES:
            avg_yawn_pred = np.mean(yawn_pred_buffer, axis=0)
            yawn_conf = avg_yawn_pred[1] * 100
            if yawn_conf > YAWN_CONFIDENCE_THRESHOLD:
                yawn_class = 'yawn'
                yawn_detected = True
            else:
                yawn_class = 'no yawn'
                yawn_conf = avg_yawn_pred[0] * 100

        if eyes_detected and len(eye_pred_buffer) == EYE_SMOOTHING_FRAMES:
            print("\nEye probabilities (raw):")
            for i, prob in enumerate(eye_pred):
                print(f"{class_names[i]}: {prob * 100:.2f}%")
            print("Eye probabilities (averaged):")
            for i, prob in enumerate(avg_eye_pred):
                print(f"{class_names[i]}: {prob * 100:.2f}%")
            print(f"Detected Eye Class: {eye_class} with confidence {eye_conf:.2f}%")
        print("\nFace probabilities:")
        for i, prob in enumerate(face_predictions):
            print(f"{class_names[i]}: {prob * 100:.2f}%")

        eye_label = f"Eyes: {eye_class} ({eye_conf:.2f}%)"
        yawn_label = f"Yawn: {yawn_class} ({yawn_conf:.2f}%)"
        cv2.putText(frame, eye_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, yawn_label, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if not face_detected:
            cv2.putText(frame, "No face detected", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        elif not eyes_detected and not yawn_detected:
            cv2.putText(frame, "No eyes/yawn detected", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Drowsiness detection and adaptive lighting trigger
        if eye_class == 'Closed_Eyes' and eye_conf > EYE_CONFIDENCE_THRESHOLD and eyes_detected:
            closed_eyes_counter += 1
            yawn_counter = 0
            print(f"Closed Eyes Count: {closed_eyes_counter}")
            if closed_eyes_counter >= CLOSED_EYES_THRESHOLD and not alert_triggered:
                cv2.putText(frame, "DROWSINESS ALERT!", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                winsound.Beep(1000, 500)
                print("Drowsiness alert triggered!")
                alert_triggered = True
                drowsiness_detected = True
        elif yawn_class == 'yawn' and yawn_conf > YAWN_CONFIDENCE_THRESHOLD:
            yawn_counter += 1
            closed_eyes_counter = 0
            print(f"Yawn Count: {yawn_counter}")
            if yawn_counter >= YAWN_THRESHOLD and not alert_triggered:
                cv2.putText(frame, "YAWN DETECTED!", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                winsound.Beep(1500, 500)  # Fixed syntax: separate call
                print("Yawning detected!")
                alert_triggered = True
                drowsiness_detected = True
        elif eye_class == 'Open_Eyes' and eye_conf > EYE_CONFIDENCE_THRESHOLD and eyes_detected:
            closed_eyes_counter = 0
            yawn_counter = 0
            alert_triggered = False
            drowsiness_detected = False
            print("Eyes open, counters reset")
        else:
            alert_triggered = False
            drowsiness_detected = False

        # Adjust brightness based on drowsiness state
        if drowsiness_detected != previous_drowsiness_state:
            adjust_display_brightness(drowsiness_detected)
            previous_drowsiness_state = drowsiness_detected

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()
    print("Drowsiness detection stopped.")

# Activity suggestions list
ACTIVITIES = [
    "Answer 5 rapid-fire trivia questions",
    "Solve a quick logic puzzle or Sudoku to wake up your brain!",
    "Try a mental math challenge: Multiply 12 by 8, then subtract 15!",
    "Play a word association game: Write 10 words related to 'energy'!",
    "Test your memory: Recall 10 items after seeing them for 30 seconds!",
]

@app.route('/')
def index():
    return render_template('index1.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start', methods=['POST'])
def start_detection():
    global running
    if not running:
        running = True
        return jsonify({'status': 'Detection started'})
    return jsonify({'status': 'Detection already running'})

@app.route('/stop', methods=['POST'])
def stop_detection():
    global running
    if running:
        running = False
        return jsonify({'status': 'Detection stopped'})
    return jsonify({'status': 'Detection not running'})

@app.route('/suggest_activity', methods=['POST'])
def suggest_activity():
    global drowsiness_detected
    activity = random.choice(ACTIVITIES)
    return jsonify({'activity': activity, 'drowsy': drowsiness_detected})

if __name__ == '__main__':
    try:
        sbc.set_brightness(50)  # Initial normal brightness
        app.run(debug=True, threaded=True)
    finally:
        stop_event.set()
        if cap is not None and cap.isOpened():
            cap.release()
        sbc.set_brightness(50)  # Reset on exit
        print("Application stopped.")