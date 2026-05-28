# Smart Attendance System using Face Recognition

A Flask-based face recognition attendance management system that automatically captures and recognizes faces to mark attendance.

## Features

- **Face Capture**: Capture multiple face images for student registration
- **Face Recognition**: AI-powered face recognition using LBPH algorithm
- **Automatic Attendance**: Automatically marks attendance when a face is recognized
- **Web Interface**: User-friendly web interface for registration and viewing attendance
- **CSV Export**: Export attendance records to CSV format

## Project Structure

```
Smart-Attendance-System/
├── app.py                    # Main Flask application
├── capture_faces.py          # Face capture script
├── recognize_faces.py        # Face recognition script
├── train_model.py           # Model training script
├── requirements.txt         # Python dependencies
├── README.md                 # This file
├── dataset/                  # Student face images
│   ├── student1/
│   │   ├── img1.jpg
│   │   └── ...
│   └── student2/
├── trainer/                  # Trained model files
│   └── trainer.yml
├── attendance/               # Attendance records
│   └── attendance.csv
├── models/                   # Model definitions
│   └── face_recognition_model.py
├── utils/                    # Helper functions
│   └── helper_functions.py
├── static/                   # Static files
│   ├── css/
│   │   └── style.css
│   └── images/
└── templates/                # HTML templates
    ├── index.html
    ├── register.html
    └── attendance.html
```

## Installation

1. **Clone or download the project**

2. **Create a virtual environment** (recommended)

```
bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate

```

3. **Install dependencies**

```
bash
   pip install -r requirements.txt

```

## Usage

### 1. Start the Web Application

```
bash
python app.py
```

The application will run at `http://localhost:5000`

### 2. Register a Student

1. Open browser and go to `http://localhost:5000/register`
2. Enter student name and ID
3. Click "Start Capture" to capture face images
4. Capture at least 20 images for better recognition
5. Click "Train Model" to train the recognition model

### 3. Mark Attendance

1. Go to `http://localhost:5000/attendance`
2. Click "Start Recognition" to begin
3. The system will automatically recognize faces and mark attendance
4. View attendance records in the table below

### 4. Using Command Line

**Capture Faces:**

```
bash
python capture_faces.py student_name 20
```

**Train Model:**

```bash
python train_model.py
```

**Run Recognition:**

```
bash
python recognize_faces.py
```

## How It Works

1. **Face Detection**: Uses Haar Cascade classifiers to detect faces in images
2. **Face Recognition**: Uses LBPH (Local Binary Patterns Histograms) algorithm
3. **Training**: Collects multiple face images and trains the model
4. **Recognition**: Compares detected faces with trained model
5. **Attendance**: Automatically logs recognized faces with timestamp

## Technologies Used

- **Backend**: Flask (Python web framework)
- **Computer Vision**: OpenCV
- **Face Recognition**: OpenCV LBPH Face Recognizer
- **Frontend**: HTML, CSS, JavaScript

## Requirements

- Python 3.7+
- Webcam
- Sufficient lighting for face detection

## Notes

- Ensure good lighting for accurate face detection
- Capture at least 20 images per student for better accuracy
- Train the model after adding new students
- The model file (`trainer.yml`) will be created after training

## Troubleshooting

1. **No face detected**: Ensure proper lighting and face is clearly visible
2. **Model not loaded**: Run the training script first
3. **Webcam not working**: Check if webcam is connected and accessible
4. **Permission errors**: Ensure write permissions for dataset and trainer folders

## License

This project is for educational purposes.
