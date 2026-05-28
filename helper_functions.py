"""
Helper Functions for Smart Attendance System
"""

import os
import csv
from datetime import datetime

def get_timestamp():
    """
    Get current timestamp
    
    Returns:
        str: Current timestamp in format 'YYYY-MM-DD HH:MM:SS'
    """
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def get_date():
    """
    Get current date
    
    Returns:
        str: Current date in format 'YYYY-MM-DD'
    """
    return datetime.now().strftime('%Y-%m-%d')

def get_time():
    """
    Get current time
    
    Returns:
        str: Current time in format 'HH:MM:SS'
    """
    return datetime.now().strftime('%H:%M:%S')

def mark_attendance(name, attendance_file='attendance/attendance.csv'):
    """
    Mark attendance for a student
    
    Args:
        name: Name of the student
        attendance_file: Path to attendance CSV file
    """
    if name == "Unknown" or not name:
        return False
    
    date = get_date()
    time = get_time()
    
    # Create attendance directory if not exists
    os.makedirs(os.path.dirname(attendance_file), exist_ok=True)
    
    # Check if already marked today
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 3 and row[0] == name and row[2] == date:
                    return False  # Already marked
    
    # Mark attendance
    with open(attendance_file, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, time, date, 'Present'])
    
    return True

def get_attendance_records(attendance_file='attendance/attendance.csv'):
    """
    Get all attendance records
    
    Args:
        attendance_file: Path to attendance CSV file
        
    Returns:
        list: List of attendance records
    """
    records = []
    
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                records.append(row)
    
    return records

def get_student_attendance(name, attendance_file='attendance/attendance.csv'):
    """
    Get attendance records for a specific student
    
    Args:
        name: Name of the student
        attendance_file: Path to attendance CSV file
        
    Returns:
        list: List of attendance records for the student
    """
    records = []
    
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 1 and row[0] == name:
                    records.append(row)
    
    return records

def get_attendance_by_date(date, attendance_file='attendance/attendance.csv'):
    """
    Get attendance records for a specific date
    
    Args:
        date: Date in format 'YYYY-MM-DD'
        attendance_file: Path to attendance CSV file
        
    Returns:
        list: List of attendance records for the date
    """
    records = []
    
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 3 and row[2] == date:
                    records.append(row)
    
    return records

def get_registered_students(dataset_path='dataset'):
    """
    Get list of registered students
    
    Args:
        dataset_path: Path to dataset directory
        
    Returns:
        list: List of student names
    """
    students = []
    
    if os.path.exists(dataset_path):
        for student in os.listdir(dataset_path):
            student_path = os.path.join(dataset_path, student)
            if os.path.isdir(student_path):
                students.append(student)
    
    return sorted(students)

def get_student_image_count(name, dataset_path='dataset'):
    """
    Get number of images for a student
    
    Args:
        name: Name of the student
        dataset_path: Path to dataset directory
        
    Returns:
        int: Number of images
    """
    student_path = os.path.join(dataset_path, name)
    
    if os.path.exists(student_path):
        images = [f for f in os.listdir(student_path) 
                  if f.endswith(('.jpg', '.jpeg', '.png'))]
        return len(images)
    
    return 0

def create_csv_header(attendance_file='attendance/attendance.csv'):
    """
    Create CSV file with header if not exists
    
    Args:
        attendance_file: Path to attendance CSV file
    """
    if not os.path.exists(attendance_file):
        os.makedirs(os.path.dirname(attendance_file), exist_ok=True)
        with open(attendance_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Name', 'Time', 'Date', 'Status'])

def validate_name(name):
    """
    Validate student name
    
    Args:
        name: Name to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    if not name or len(name.strip()) == 0:
        return False
    
    # Check for invalid characters
    invalid_chars = ['<', '>', ':', '"', '/', '\\', '|', '?', '*']
    for char in invalid_chars:
        if char in name:
            return False
    
    return True
