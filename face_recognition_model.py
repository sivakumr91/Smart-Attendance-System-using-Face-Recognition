"""
Face Recognition Model
Wrapper for OpenCV face recognizer
"""

import cv2
import numpy as np
import os

class FaceRecognitionModel:
    """Face recognition model wrapper"""
    
    def __init__(self, model_path=None):
        """
        Initialize the face recognition model
        
        Args:
            model_path: Path to trained model file
        """
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.model_path = model_path
        self.labels = {}
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        
        # Load face detection cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def load_model(self, model_path):
        """Load trained model from file"""
        try:
            self.recognizer.read(model_path)
            # Try to load labels if available
            label_path = os.path.join(os.path.dirname(model_path), 'labels.txt')
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split(',')
                        if len(parts) == 2:
                            self.labels[int(parts[0])] = parts[1]
            print(f"Model loaded from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def save_model(self, model_path):
        """Save trained model to file"""
        self.recognizer.save(model_path)
        # Save labels
        label_path = os.path.join(os.path.dirname(model_path), 'labels.txt')
        with open(label_path, 'w') as f:
            for label, name in self.labels.items():
                f.write(f"{label},{name}\n")
        print(f"Model saved to {model_path}")
    
    def train(self, faces, labels):
        """
        Train the model with face images
        
        Args:
            faces: List of face images (grayscale)
            labels: List of corresponding labels
        """
        self.recognizer.train(faces, np.array(labels))
        print(f"Model trained with {len(faces)} samples")
    
    def predict(self, face_image):
        """
        Predict the identity of a face
        
        Args:
            face_image: Grayscale face image
            
        Returns:
            tuple: (label, confidence)
        """
        label, confidence = self.recognizer.predict(face_image)
        name = self.labels.get(label, "Unknown")
        return label, confidence, name
    
    def detect_faces(self, image):
        """
        Detect faces in an image
        
        Args:
            image: Input image (color or grayscale)
            
        Returns:
            list: List of face rectangles (x, y, w, h)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces
    
    def recognize(self, image):
        """
        Recognize faces in an image
        
        Args:
            image: Input image
            
        Returns:
            list: List of recognized faces with details
        """
        results = []
        faces = self.detect_faces(image)
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            label, confidence, name = self.predict(roi_gray)
            
            results.append({
                'x': x,
                'y': y,
                'w': w,
                'h': h,
                'label': label,
                'name': name,
                'confidence': confidence
            })
        
        return results
    
    def add_label(self, label, name):
        """Add a label mapping"""
        self.labels[label] = name
