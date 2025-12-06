# scripts/webcam_detect_all_emotions.py

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# -------------------------------
# Load your trained model
# -------------------------------
model_path = r"C:\Users\prath\OneDrive\Documents\Desktop\emotion detection\emotion_cnn_model.h5"
model = load_model(model_path)

# Emotion labels (same order as your training)
labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Colors for each emotion (BGR format)
colors = {
    'Angry': (0, 0, 255),      # Red
    'Disgust': (0, 255, 0),    # Green
    'Fear': (255, 0, 0),       # Blue
    'Happy': (0, 255, 255),    # Yellow
    'Neutral': (255, 255, 255),# White
    'Sad': (255, 0, 255),      # Purple
    'Surprise': (0, 165, 255)  # Orange
}

# -------------------------------
# Initialize webcam
# -------------------------------
cap = cv2.VideoCapture(0)  # 0 = default webcam

# Load OpenCV face detector
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# -------------------------------
# Real-time detection loop
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray / 255.0
        roi_gray = np.expand_dims(roi_gray, axis=0)
        roi_gray = np.expand_dims(roi_gray, axis=-1)

        # Predict emotion
        prediction = model.predict(roi_gray)
        emotion = labels[np.argmax(prediction)]

        # Draw rectangle & label for all emotions
        color = colors.get(emotion, (255, 255, 255))  # default white
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
