"""
Face Recognition and Attendance Marking
"""

import cv2
import numpy as np
import os
from datetime import datetime
import csv

# Load face detection cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Global variables for recognition
recognizer = None
name_mapping = {}

def load_recognizer():
    """Load the trained face recognizer"""
    global recognizer, name_mapping
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        if os.path.exists('trainer/trainer.yml'):
            recognizer.read('trainer/trainer.yml')
            
            # Build name mapping from dataset folders
            if os.path.exists('dataset'):
                names = []
                for i, name in enumerate(sorted(os.listdir('dataset'))):
                    if os.path.isdir(os.path.join('dataset', name)):
                        names.append(name)
                name_mapping = {i: name for i, name in enumerate(names)}
            return True
    except Exception as e:
        print(f"Error loading recognizer: {e}")
    return False


def gen(camera):
    """Generator function for streaming video frames"""
    while True:
        frame = camera.get_frame()
        if frame is None:
            break
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


class VideoCamera:
    """Video camera class for face recognition"""
    
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        self.recognizer = None
        self.name_mapping = {}
        self.load_model()
        
    def __del__(self):
        self.video.release()
    
    def load_model(self):
        """Load the trained model"""
        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            if os.path.exists('trainer/trainer.yml'):
                self.recognizer.read('trainer/trainer.yml')
                
                # Build name mapping
                if os.path.exists('dataset'):
                    names = []
                    for name in sorted(os.listdir('dataset')):
                        if os.path.isdir(os.path.join('dataset', name)):
                            names.append(name)
                    self.name_mapping = {i: name for i, name in enumerate(names)}
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def get_frame(self):
        """Recognize faces in frame"""
        success, frame = self.video.read()
        if not success:
            return None
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Recognize face
            roi_gray = gray[y:y+h, x:x+w]
            
            if self.recognizer:
                try:
                    label, confidence = self.recognizer.predict(roi_gray)
                    
                    if confidence < 100:  # Confidence threshold
                        name = self.name_mapping.get(label, "Unknown")
                        # Mark attendance
                        mark_attendance(name)
                    else:
                        name = "Unknown"
                    
                    # Display name and confidence
                    cv2.putText(frame, f"{name} ({int(confidence)})", (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                except Exception as e:
                    print(f"Recognition error: {e}")
                    cv2.putText(frame, "Unknown", (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Model Not Loaded", (x, y-10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Encode frame
        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()


def recognize_and_mark_attendance():
    """Main function for face recognition and attendance"""
    load_recognizer()
    
    if not recognizer:
        print("Error: Model not loaded. Please train the model first.")
        return
    
    video = cv2.VideoCapture(0)
    
    print("Starting face recognition for attendance...")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = video.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            
            try:
                label, confidence = recognizer.predict(roi_gray)
                
                if confidence < 100:
                    name = name_mapping.get(label, "Unknown")
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, name, (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Mark attendance
                    mark_attendance(name)
                else:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(frame, "Unknown", (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            except:
                pass
        
        cv2.imshow('Face Recognition - Attendance', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    video.release()
    cv2.destroyAllWindows()


def mark_attendance(name):
    """Mark attendance for a recognized face"""
    if name == "Unknown":
        return
    
    date = datetime.now().strftime('%Y-%m-%d')
    time = datetime.now().strftime('%H:%M:%S')
    attendance_file = 'attendance/attendance.csv'
    
    # Check if already marked today
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if name in line and date in line:
                    return
    
    # Mark attendance
    with open(attendance_file, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, time, date, 'Present'])
        print(f"Attendance marked for {name} at {time}")


if __name__ == '__main__':
    recognize_and_mark_attendance()
