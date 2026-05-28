"""
Smart Attendance System using Face Recognition
Main Flask Application
"""

from flask import Flask, render_template, request, redirect, url_for, Response, jsonify
import cv2
import numpy as np
import os
from datetime import datetime
import csv
from models.face_recognition_model import FaceRecognitionModel
from utils.helper_functions import get_timestamp, mark_attendance

app = Flask(__name__)
app.config['SECRET_KEY'] = 'smart-attendance-secret-key-2024'
app.config['UPLOAD_FOLDER'] = 'dataset'

# Initialize the face recognition model
face_recognition_model = None

def init_model():
    """Initialize the face recognition model"""
    global face_recognition_model
    model_path = 'models/face_recognition_model.xml'
    if os.path.exists(model_path):
        face_recognition_model = FaceRecognitionModel(model_path)
    else:
        face_recognition_model = FaceRecognitionModel()

# Ensure required directories exist
os.makedirs('dataset', exist_ok=True)
os.makedirs('trainer', exist_ok=True)
os.makedirs('attendance', exist_ok=True)
os.makedirs('static/css', exist_ok=True)
os.makedirs('static/images', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('utils', exist_ok=True)
os.makedirs('templates', exist_ok=True)

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/register')
def register():
    """Registration page"""
    return render_template('register.html')

@app.route('/attendance')
def attendance_page():
    """Attendance page"""
    return render_template('attendance.html')

@app.route('/capture', methods=['GET', 'POST'])
def capture():
    """Capture faces for registration"""
    if request.method == 'POST':
        student_name = request.form.get('name')
        student_id = request.form.get('student_id')
        
        if not student_name or not student_id:
            return jsonify({'success': False, 'message': 'Name and Student ID are required'})
        
        # Create student directory
        student_folder = os.path.join('dataset', student_name)
        os.makedirs(student_folder, exist_ok=True)
        
        return jsonify({'success': True, 'message': f'Ready to capture faces for {student_name}', 'student_folder': student_folder})
    
    return render_template('register.html')

@app.route('/video_feed/<student_name>')
def video_feed(student_name):
    """Video feed for face capture"""
    from capture_faces import VideoCamera, gen
    return Response(gen(VideoCamera(student_name)),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/recognize')
def recognize():
    """Start face recognition for attendance"""
    return render_template('attendance.html')

@app.route('/video_feed_recognize')
def video_feed_recognize():
    """Video feed for face recognition"""
    from recognize_faces import VideoCamera, gen
    return Response(gen(VideoCamera()),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/train')
def train():
    """Train the face recognition model"""
    from train_model import train_face_recognizer
    try:
        result = train_face_recognizer()
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/get_students')
def get_students():
    """Get list of registered students"""
    students = []
    if os.path.exists('dataset'):
        for student in os.listdir('dataset'):
            student_path = os.path.join('dataset', student)
            if os.path.isdir(student_path):
                students.append(student)
    return jsonify(students)

@app.route('/get_attendance')
def get_attendance():
    """Get attendance records"""
    attendance_file = 'attendance/attendance.csv'
    records = []
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                records.append(row)
    return jsonify(records)

@app.route('/download_attendance')
def download_attendance():
    """Download attendance CSV"""
    return Response(
        generate_csv(),
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=attendance.csv"}
    )

def generate_csv():
    """Generate CSV content for attendance"""
    attendance_file = 'attendance/attendance.csv'
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            for line in f:
                yield line
    else:
        yield "Name,Time,Date,Status"

if __name__ == '__main__':
    init_model()
    app.run(debug=True, port=5000)
