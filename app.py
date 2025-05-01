# File: app.py
from flask import Flask, render_template, Response
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

import utils.transport
import utils.session
app = Flask(__name__)

# Load the pre-trained model
model = load_model('face_mask_detection_model.h5')

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Class labels and colors
class_labels = ['with_mask', 'without_mask', 'mask_weared_incorrect']
class_colors = [(0, 255, 0), (0, 0, 255), (0, 0, 255)]  # Green for with_mask, red for others

def detect_mask(frame):
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    for (x, y, w, h) in faces:
        # Extract face ROI
        face_roi = frame[y:y+h, x:x+w]
        
        # Preprocess for model
        face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = img_to_array(face)
        face = preprocess_input(face)
        face = np.expand_dims(face, axis=0)
        
        # Make prediction
        prediction = model.predict(face)[0]
        label_idx = np.argmax(prediction)
        label = class_labels[label_idx]
        color = class_colors[label_idx]
        
        # Draw bounding box and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        # Put text with better visibility
        cv2.rectangle(frame, (x, y-40), (x+w, y), color, -1)
        cv2.putText(frame, f"{label}: {prediction[label_idx]:.2f}", 
                   (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    return frame

def generate_frames():
    camera = cv2.VideoCapture(0)  # Use default camera
    
    while True:
        success, frame = camera.read()
        if not success:
            break
            
        # Process frame
        output_frame = detect_mask(frame)
        
        # Convert to jpeg format
        ret, buffer = cv2.imencode('.jpg', output_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    camera.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)