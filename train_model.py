"""
Train Face Recognition Model
"""

import cv2
import numpy as np
import os
from PIL import Image

def train_face_recognizer():
    """
    Train the face recognition model using captured images
    
    Returns:
        dict: Result with success status and message
    """
    # Initialize face recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    
    # Path to dataset
    path = 'dataset'
    
    # Get all images and labels
    faces = []
    labels = []
    label_names = {}
    
    if not os.path.exists(path):
        return {'success': False, 'message': 'Dataset folder not found'}
    
    # Get all student folders
    students = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    
    # Also check for images directly in dataset folder (without subfolder)
    direct_images = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not students and not direct_images:
        return {'success': False, 'message': 'No students found in dataset'}
    
    # If there are direct images, create a default student folder for them
    if direct_images and not students:
        default_student = "Student"
        student_path = os.path.join(path, default_student)
        os.makedirs(student_path, exist_ok=True)
        
        # Move direct images to the student folder
        for img in direct_images:
            src = os.path.join(path, img)
            dst = os.path.join(student_path, img)
            os.rename(src, dst)
            print(f"Moved {img} to {default_student} folder")
        
        students = [default_student]
    
    print("Training the model...")
    print(f"Found {len(students)} students")
    
    for idx, student in enumerate(students):
        label_names[idx] = student
        student_path = os.path.join(path, student)
        
        # Get all images for this student
        for image_name in os.listdir(student_path):
            if image_name.endswith(('.jpg', '.jpeg', '.png')):
                image_path = os.path.join(student_path, image_name)
                
                # Convert to grayscale
                gray = Image.open(image_path).convert('L')
                gray_array = np.array(gray, 'uint8')
                
                # Detect face
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                face_rects = face_cascade.detectMultiScale(gray_array, 1.3, 5)
                
                for (x, y, w, h) in face_rects:
                    faces.append(gray_array[y:y+h, x:x+w])
                    labels.append(idx)
        
        print(f"Processed images for: {student}")
    
    if len(faces) == 0:
        return {'success': False, 'message': 'No faces found in dataset images'}
    
    # Train the recognizer
    recognizer.train(faces, np.array(labels))
    
    # Save the model
    os.makedirs('trainer', exist_ok=True)
    model_path = 'trainer/trainer.yml'
    recognizer.save(model_path)
    
    # Save label mapping
    with open('trainer/labels.txt', 'w') as f:
        for label, name in label_names.items():
            f.write(f"{label},{name}\n")
    
    print(f"Model trained successfully!")
    print(f"Model saved to: {model_path}")
    print(f"Total faces trained: {len(faces)}")
    
    return {
        'success': True, 
        'message': f'Model trained successfully with {len(faces)} faces',
        'students': len(students)
    }


def train_model_cli():
    """Command line interface for training"""
    result = train_face_recognizer()
    if result['success']:
        print(f"\nSuccess: {result['message']}")
    else:
        print(f"\nError: {result['message']}")


if __name__ == '__main__':
    train_model_cli()
