"""
Capture Face Images for Registration
"""

import cv2
import os
import numpy as np
from flask import Flask, render_template, request, jsonify, Response

# Initialize face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def gen(camera):
    """Generator function for streaming video frames"""
    while True:
        frame = camera.get_frame()
        if frame is None:
            break
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


class VideoCamera:
    """Video camera class for face capture"""
    
    def __init__(self, student_name):
        self.video = cv2.VideoCapture(0)
        self.student_name = student_name
        self.count = 0
        self.student_folder = os.path.join('dataset', student_name)
        os.makedirs(self.student_folder, exist_ok=True)
        
    def __del__(self):
        self.video.release()
    
    def get_frame(self):
        """Capture and process frame"""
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
            
            # Crop face
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]
            
            # Save face image
            self.count += 1
            img_name = f"{self.student_folder}/img{self.count}.jpg"
            cv2.imwrite(img_name, roi_gray)
            
            # Display count
            cv2.putText(frame, f"Images Captured: {self.count}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Encode frame
        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()


def capture_faces(student_name, num_images=20):
    """
    Capture multiple face images for a student
    
    Args:
        student_name: Name of the student
        num_images: Number of images to capture
    """
    video = cv2.VideoCapture(0)
    count = 0
    student_folder = os.path.join('dataset', student_name)
    os.makedirs(student_folder, exist_ok=True)
    
    print(f"Capturing {num_images} images for {student_name}...")
    print("Press 'q' to quit early")
    
    while count < num_images:
        ret, frame = video.read()
        if not ret:
            print("Failed to capture frame")
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            count += 1
            img_name = f"{student_folder}/img{count}.jpg"
            cv2.imwrite(img_name, roi_gray)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        cv2.imshow('Face Capture', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    video.release()
    cv2.destroyAllWindows()
    print(f"Captured {count} images for {student_name}")
    return count


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        name = sys.argv[1]
        num = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        capture_faces(name, num)
    else:
        print("Usage: python capture_faces.py <student_name> [num_images]")
