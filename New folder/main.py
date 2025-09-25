import cv2
import numpy as np
import mediapipe as mp
from datetime import datetime
import json
import os
import threading
import time
from collections import deque
import argparse
import mysql.connector
from mysql.connector import Error

class HairTracker:
    def __init__(self, config_file="config.json"):
        """Initialize the enhanced hair tracking system"""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Load configuration
        self.config = self.load_config(config_file)
        
        # Violation tracking with smoothing
        self.violations = []
        self.violation_history = deque(maxlen=10)  # Store last 10 frames
        self.is_violation_active = False
        self.violation_start_time = None
        self.violation_duration = 0
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Hair detection parameters (enhanced)
        self.hair_colors = {
            'black': {'lower': np.array([0, 0, 0]), 'upper': np.array([180, 255, 50])},
            'brown': {'lower': np.array([0, 50, 20]), 'upper': np.array([20, 255, 100])},
            'blonde': {'lower': np.array([15, 30, 50]), 'upper': np.array([35, 255, 200])},
            'red': {'lower': np.array([0, 50, 50]), 'upper': np.array([10, 255, 150])},
            'gray': {'lower': np.array([0, 0, 30]), 'upper': np.array([180, 30, 150])}
        }
        
        # Calibration data
        self.calibration_data = None
        self.is_calibrated = False
        
        # Advanced detection parameters
        self.detection_sensitivity = self.config.get('detection_sensitivity', 0.3)
        self.violation_cooldown = self.config.get('violation_cooldown', 2.0)  # seconds
        self.last_violation_time = 0
        
        # Visual feedback settings
        self.show_debug_info = self.config.get('show_debug_info', True)
        self.show_landmarks = self.config.get('show_landmarks', True)
        self.show_hair_mask = self.config.get('show_hair_mask', False)
        self.show_bounding_boxes = self.config.get('show_bounding_boxes', True)
        
        # Fullscreen settings
        self.is_fullscreen = False
        self.window_name = 'Enhanced Hair Tracker'
        self.original_size = None
        
        # Multi-person tracking
        self.tracked_persons = {}  # Dictionary to store person data
        self.next_person_id = 1
        self.person_tracking_threshold = 0.7  # Confidence threshold for person tracking
        
        # Student database
        self.student_database = self.load_student_database()
        self.student_faces = {}  # Store face encodings for each student
        self.face_recognition_model = None
        self.initialize_face_recognition()
        self.pending_registration = None
        
        # Database connection
        self.db_connection = None
        self.initialize_database()
    
    def load_config(self, config_file):
        """Load configuration from JSON file"""
        default_config = {
            'detection_sensitivity': 0.3,
            'violation_cooldown': 2.0,
            'hair_color': 'black',
            'show_debug_info': True,
            'show_landmarks': True,
            'show_hair_mask': False,
            'save_violation_images': True,
            'auto_save_reports': True
        }
        
        try:
            if os.path.exists(config_file):
                with open(config_file, 'r') as f:
                    config = json.load(f)
                return {**default_config, **config}
            else:
                # Create default config file
                with open(config_file, 'w') as f:
                    json.dump(default_config, f, indent=2)
                return default_config
        except Exception as e:
            print(f"Error loading config: {e}. Using defaults.")
            return default_config
    
    def load_student_database(self):
        """Load student database from JSON file"""
        default_students = {
            "students": [
                {
                    "student_id": "STU001",
                    "name": "John Doe",
                    "section": "Grade 10-A",
                    "face_encoding": None,
                    "registered_date": datetime.now().isoformat()
                },
                {
                    "student_id": "STU002", 
                    "name": "Jane Smith",
                    "section": "Grade 10-B",
                    "face_encoding": None,
                    "registered_date": datetime.now().isoformat()
                }
            ]
        }
        
        try:
            if os.path.exists("student_database.json"):
                with open("student_database.json", 'r') as f:
                    return json.load(f)
            else:
                # Create default database
                with open("student_database.json", 'w') as f:
                    json.dump(default_students, f, indent=2)
                return default_students
        except Exception as e:
            print(f"Error loading student database: {e}")
            return default_students
    
    def save_student_database(self):
        """Save student database to JSON file"""
        try:
            with open("student_database.json", 'w') as f:
                json.dump(self.student_database, f, indent=2)
            print("Student database saved successfully")
        except Exception as e:
            print(f"Error saving student database: {e}")
    
    def initialize_face_recognition(self):
        """Initialize face recognition model"""
        try:
            # Try to import face_recognition library
            import face_recognition
            self.face_recognition_model = face_recognition
            print("Face recognition model initialized successfully")
        except ImportError:
            print("Face recognition library not available. Using basic ID assignment.")
            self.face_recognition_model = None
    
    def extract_face_encoding(self, frame, landmarks):
        """Extract face encoding for student identification"""
        if not self.face_recognition_model:
            return None
        
        try:
            # Get face bounding box
            h, w = frame.shape[:2]
            x_coords = []
            y_coords = []
            
            for landmark in landmarks.landmark:
                x_coords.append(int(landmark.x * w))
                y_coords.append(int(landmark.y * h))
            
            if x_coords and y_coords:
                # Create bounding box with padding
                padding = 20
                x_min = max(0, int(min(x_coords) - padding))
                y_min = max(0, int(min(y_coords) - padding))
                x_max = min(w, int(max(x_coords) + padding))
                y_max = min(h, int(max(y_coords) + padding))
                
                # Extract face region
                face_region = frame[y_min:y_max, x_min:x_max]
                
                if face_region.size > 0:
                    # Convert BGR to RGB for face_recognition
                    rgb_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
                    
                    # Get face encodings
                    encodings = self.face_recognition_model.face_encodings(rgb_face)
                    if encodings:
                        return encodings[0]
        except Exception as e:
            print(f"Error extracting face encoding: {e}")
        
        return None
    
    def identify_student(self, face_encoding):
        """Identify student based on face encoding"""
        if not self.face_recognition_model or face_encoding is None:
            return None
        
        try:
            for student in self.student_database["students"]:
                if student["face_encoding"] is not None:
                    # Compare face encodings
                    stored_encoding = np.array(student["face_encoding"])
                    matches = self.face_recognition_model.compare_faces([stored_encoding], face_encoding, tolerance=0.6)
                    
                    if matches[0]:
                        return student
        except Exception as e:
            print(f"Error identifying student: {e}")
        
        return None
    
    def register_new_student(self, student_id, name, section, face_encoding):
        """Register a new student in the database"""
        new_student = {
            "student_id": student_id,
            "name": name,
            "section": section,
            "face_encoding": face_encoding.tolist() if face_encoding is not None else None,
            "registered_date": datetime.now().isoformat()
        }
        
        self.student_database["students"].append(new_student)
        self.save_student_database()
        print(f"Student {name} ({student_id}) registered successfully!")
    
    def calibrate_hair_color(self, frame, landmarks):
        """Calibrate hair color detection based on user's hair"""
        print("Calibration mode: Position your hair above eyebrows and press 'c'")
        
        left_eyebrow, right_eyebrow = self.get_eyebrow_landmarks(landmarks)
        if not left_eyebrow or not right_eyebrow:
            return False
        
        # Sample hair color from forehead region
        h, w = frame.shape[:2]
        forehead_region = self.get_forehead_region(frame, landmarks)
        
        if forehead_region is not None:
            # Convert to HSV and analyze color distribution
            hsv_region = cv2.cvtColor(forehead_region, cv2.COLOR_BGR2HSV)
            
            # Calculate mean and std of hair color
            mean_color = np.mean(hsv_region.reshape(-1, 3), axis=0)
            std_color = np.std(hsv_region.reshape(-1, 3), axis=0)
            
            # Create adaptive color range
            lower = np.maximum(0, mean_color - 2 * std_color)
            upper = np.minimum(255, mean_color + 2 * std_color)
            
            self.calibration_data = {
                'lower': lower.astype(np.uint8),
                'upper': upper.astype(np.uint8),
                'mean': mean_color.astype(np.uint8)
            }
            
            self.is_calibrated = True
            print(f"Calibration complete! Hair color range: {lower} - {upper}")
            return True
        
        return False
    
    def get_forehead_region(self, frame, landmarks):
        """Extract forehead region for hair color analysis"""
        h, w = frame.shape[:2]
        
        # Forehead landmarks
        forehead_points = [10, 151, 9, 8, 107, 55, 65, 52, 53, 46]
        
        pixel_points = []
        for idx in forehead_points:
            if idx < len(landmarks.landmark):
                point = landmarks.landmark[idx]
                x = int(point.x * w)
                y = int(point.y * h)
                pixel_points.append([x, y])
        
        if len(pixel_points) >= 3:
            # Create mask for forehead region
            mask = np.zeros((h, w), dtype=np.uint8)
            pts = np.array(pixel_points, np.int32)
            cv2.fillPoly(mask, [pts], 255)
            
            # Extract region
            forehead_region = cv2.bitwise_and(frame, frame, mask=mask)
            return forehead_region
        
        return None
    
    def get_face_bounding_box(self, landmarks):
        """Calculate bounding box around detected face"""
        h, w = frame.shape[:2] if 'frame' in locals() else (480, 640)
        
        # Get all landmark points
        x_coords = []
        y_coords = []
        
        for landmark in landmarks.landmark:
            x_coords.append(landmark.x * w)
            y_coords.append(landmark.y * h)
        
        if x_coords and y_coords:
            # Calculate bounding box with padding
            padding = 20
            x_min = max(0, int(min(x_coords) - padding))
            y_min = max(0, int(min(y_coords) - padding))
            x_max = min(w, int(max(x_coords) + padding))
            y_max = min(h, int(max(y_coords) + padding))
            
            return (x_min, y_min, x_max - x_min, y_max - y_min)
        
        return None
    
    def calculate_face_center(self, landmarks):
        """Calculate center point of the face"""
        h, w = frame.shape[:2] if 'frame' in locals() else (480, 640)
        
        # Use nose tip and face center landmarks
        center_landmarks = [1, 2, 5, 6, 19, 20, 94, 125, 141, 235, 236, 3, 51, 48, 115, 131, 134, 102, 49, 220, 305, 281, 360, 279]
        
        x_coords = []
        y_coords = []
        
        for idx in center_landmarks:
            if idx < len(landmarks.landmark):
                landmark = landmarks.landmark[idx]
                x_coords.append(landmark.x * w)
                y_coords.append(landmark.y * h)
        
        if x_coords and y_coords:
            center_x = int(np.mean(x_coords))
            center_y = int(np.mean(y_coords))
            return (center_x, center_y)
        
        return None
    
    def assign_person_id(self, face_center):
        """Assign or update person ID based on face center position"""
        if face_center is None:
            return None
        
        # Check if this face center matches any existing person
        for person_id, person_data in self.tracked_persons.items():
            if person_data['last_center'] is not None:
                # Calculate distance between centers
                distance = np.sqrt((face_center[0] - person_data['last_center'][0])**2 + 
                                 (face_center[1] - person_data['last_center'][1])**2)
                
                # If distance is small, update existing person
                if distance < 50:  # Threshold for same person
                    person_data['last_center'] = face_center
                    person_data['frames_since_seen'] = 0
                    return person_id
        
        # If no match found, create new person
        person_id = self.next_person_id
        self.tracked_persons[person_id] = {
            'violations': 0,
            'last_center': face_center,
            'frames_since_seen': 0,
            'total_violation_time': 0,
            'first_seen': datetime.now(),
            'last_violation_time': 0,
            'student_info': None,  # Will be filled when student is identified
            'face_encoding': None,  # Store face encoding for identification
            'identification_attempts': 0
        }
        self.next_person_id += 1
        return person_id
    
    def update_person_tracking(self):
        """Update person tracking data"""
        # Increment frames since seen for all persons
        persons_to_remove = []
        for person_id, person_data in self.tracked_persons.items():
            person_data['frames_since_seen'] += 1
            
            # Remove person if not seen for too long
            if person_data['frames_since_seen'] > 30:  # 30 frames = ~1 second at 30fps
                persons_to_remove.append(person_id)
        
        # Remove old persons
        for person_id in persons_to_remove:
            del self.tracked_persons[person_id]
    
    def attempt_student_identification(self, person_id, frame, landmarks):
        """Attempt to identify student for a tracked person"""
        if person_id not in self.tracked_persons:
            return
        
        person_data = self.tracked_persons[person_id]
        
        # Skip if already identified or too many attempts
        if person_data['student_info'] is not None or person_data['identification_attempts'] > 10:
            return
        
        # Extract face encoding
        face_encoding = self.extract_face_encoding(frame, landmarks)
        if face_encoding is not None:
            person_data['face_encoding'] = face_encoding
            
            # Try to identify student
            student_info = self.identify_student(face_encoding)
            if student_info:
                person_data['student_info'] = student_info
                print(f"Student identified: {student_info['name']} ({student_info['student_id']}) - {student_info['section']}")
            else:
                person_data['identification_attempts'] += 1
        
    def get_eyebrow_landmarks(self, landmarks):
        """Extract eyebrow landmark points"""
        # Left eyebrow landmarks (MediaPipe face mesh)
        left_eyebrow = [
            70, 63, 105, 66, 107, 55, 65, 52, 53, 46
        ]
        
        # Right eyebrow landmarks
        right_eyebrow = [
            296, 334, 293, 300, 276, 283, 282, 295, 285, 336
        ]
        
        left_eyebrow_points = []
        right_eyebrow_points = []
        
        for idx in left_eyebrow:
            if idx < len(landmarks.landmark):
                point = landmarks.landmark[idx]
                left_eyebrow_points.append([point.x, point.y])
        
        for idx in right_eyebrow:
            if idx < len(landmarks.landmark):
                point = landmarks.landmark[idx]
                right_eyebrow_points.append([point.x, point.y])
        
        return left_eyebrow_points, right_eyebrow_points
    
    def detect_hair_in_region(self, frame, eyebrow_points):
        """Enhanced hair detection in eyebrow region with multiple color support"""
        h, w = frame.shape[:2]
        
        # Create mask for eyebrow region
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Convert eyebrow points to pixel coordinates
        pixel_points = []
        for point in eyebrow_points:
            x = int(point[0] * w)
            y = int(point[1] * h)
            pixel_points.append([x, y])
        
        if len(pixel_points) >= 3:
            # Create polygon mask around eyebrows
            pts = np.array(pixel_points, np.int32)
            cv2.fillPoly(mask, [pts], 255)
            
            # Expand the mask upward to detect hair above eyebrows
            kernel = np.ones((25, 25), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=2)
            
            # Apply mask to frame
            masked_frame = cv2.bitwise_and(frame, frame, mask=mask)
            
            # Convert to HSV for better color detection
            hsv = cv2.cvtColor(masked_frame, cv2.COLOR_BGR2HSV)
            
            # Use calibrated color range if available, otherwise use predefined
            if self.is_calibrated and self.calibration_data:
                hair_mask = cv2.inRange(hsv, 
                                      self.calibration_data['lower'], 
                                      self.calibration_data['upper'])
            else:
                # Try multiple hair colors
                hair_mask = np.zeros((h, w), dtype=np.uint8)
                hair_color = self.config.get('hair_color', 'black')
                
                if hair_color in self.hair_colors:
                    color_range = self.hair_colors[hair_color]
                    hair_mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
                else:
                    # Default to black hair
                    hair_mask = cv2.inRange(hsv, 
                                          self.hair_colors['black']['lower'], 
                                          self.hair_colors['black']['upper'])
            
            # Apply morphological operations to reduce noise
            kernel = np.ones((3, 3), np.uint8)
            hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_CLOSE, kernel)
            hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_OPEN, kernel)
            
            # Count hair pixels
            hair_pixels = cv2.countNonZero(hair_mask)
            total_pixels = cv2.countNonZero(mask)
            
            if total_pixels > 0:
                hair_ratio = hair_pixels / total_pixels
                return hair_ratio > self.detection_sensitivity, hair_mask
            
            return False, hair_mask
        
        return False, np.zeros((h, w), dtype=np.uint8)
    
    def calculate_distance_to_eyebrows(self, landmarks):
        """Calculate distance from hairline to eyebrows"""
        # Get forehead landmarks (top of face)
        forehead_points = [10, 151, 9, 8]  # Top of head landmarks
        
        # Get eyebrow landmarks
        left_eyebrow, right_eyebrow = self.get_eyebrow_landmarks(landmarks)
        
        if not left_eyebrow or not right_eyebrow:
            return float('inf')
        
        # Calculate average eyebrow position
        left_eyebrow_y = np.mean([point[1] for point in left_eyebrow])
        right_eyebrow_y = np.mean([point[1] for point in right_eyebrow])
        avg_eyebrow_y = (left_eyebrow_y + right_eyebrow_y) / 2
        
        # Calculate average forehead position
        forehead_y_values = []
        for idx in forehead_points:
            if idx < len(landmarks.landmark):
                point = landmarks.landmark[idx]
                forehead_y_values.append(point.y)
        
        if forehead_y_values:
            avg_forehead_y = np.mean(forehead_y_values)
            distance = abs(avg_forehead_y - avg_eyebrow_y)
            return distance
        
        return float('inf')
    
    def check_violation(self, frame, landmarks):
        """Enhanced violation detection with smoothing and multiple criteria"""
        left_eyebrow, right_eyebrow = self.get_eyebrow_landmarks(landmarks)
        
        if not left_eyebrow or not right_eyebrow:
            return False, 0.0
        
        # Check for hair in eyebrow regions
        left_hair_detected, left_mask = self.detect_hair_in_region(frame, left_eyebrow)
        right_hair_detected, right_mask = self.detect_hair_in_region(frame, right_eyebrow)
        
        # Calculate distance from hairline to eyebrows
        distance = self.calculate_distance_to_eyebrows(landmarks)
        
        # Calculate violation confidence score
        confidence = 0.0
        if left_hair_detected:
            confidence += 0.5
        if right_hair_detected:
            confidence += 0.5
        if distance < 0.15:  # Adjusted threshold
            confidence += 0.3
        
        # Add to violation history for smoothing
        self.violation_history.append(confidence)
        
        # Calculate smoothed confidence (average of last few frames)
        if len(self.violation_history) >= 3:
            smoothed_confidence = np.mean(list(self.violation_history)[-3:])
        else:
            smoothed_confidence = confidence
        
        # Violation occurs if smoothed confidence exceeds threshold
        is_violation = smoothed_confidence > 0.4
        
        return is_violation, smoothed_confidence
    
    def log_violation(self, person_id, frame, landmarks, confidence):
        """Log a violation with timestamp and frame"""
        timestamp = datetime.now()
        
        # Get student info if available
        student_info = None
        if person_id in self.tracked_persons:
            student_info = self.tracked_persons[person_id].get('student_info')
        
        # Save violation frame if needed
        frame_path = None
        if self.config.get('save_violation_images', True):
            try:
                os.makedirs('violations', exist_ok=True)
                timestamp_str = timestamp.strftime('%Y%m%d_%H%M%S')
                frame_path = f"violations/violation_{person_id}_{timestamp_str}.jpg"
                cv2.imwrite(frame_path, frame)
                print(f"Saved violation frame to {frame_path}")
            except Exception as e:
                print(f"Error saving violation frame: {e}")
        
        # Log to database
        self.log_violation_to_db(person_id, student_info, confidence, frame_path)
        
        # Also keep local record
        violation_data = {
            'person_id': person_id,
            'timestamp': timestamp.isoformat(),
            'confidence': confidence,
            'frame_path': frame_path
        }
        
        if student_info:
            violation_data.update({
                'student_id': student_info.get('student_id'),
                'student_name': student_info.get('name'),
                'section': student_info.get('section')
            })
        
        self.violations.append(violation_data)
        print(f"Violation logged: {violation_data}")
        
    def initialize_database(self):
        """Initialize database connection and create tables if they don't exist"""
        try:
            # Connect to MySQL database
            self.db_connection = mysql.connector.connect(
                host="localhost",
                user="root",  # Replace with your MySQL username
                password="",  # Replace with your MySQL password
                database="hair_tracking_db"
            )
            
            if self.db_connection.is_connected():
                db_cursor = self.db_connection.cursor()
                
                # Create database if not exists
                db_cursor.execute("CREATE DATABASE IF NOT EXISTS hair_tracking_db")
                db_cursor.execute("USE hair_tracking_db")
                
                # Create violations table
                db_cursor.execute("""
                    CREATE TABLE IF NOT EXISTS violations (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        person_id INT,
                        student_id VARCHAR(50),
                        student_name VARCHAR(100),
                        section VARCHAR(50),
                        violation_time DATETIME,
                        confidence FLOAT,
                        image_path VARCHAR(255)
                    )
                """)
                
                # Create students table
                db_cursor.execute("""
                    CREATE TABLE IF NOT EXISTS students (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        student_id VARCHAR(50) UNIQUE,
                        name VARCHAR(100),
                        section VARCHAR(50),
                        registered_date DATETIME
                    )
                """)
                
                print("Successfully connected to MySQL database")
                
        except Error as e:
            print(f"Error connecting to MySQL database: {e}")
            self.db_connection = None
    
    def log_violation_to_db(self, person_id, student_info, confidence, image_path=None):
        """Log violation to MySQL database"""
        if not self.db_connection or not self.db_connection.is_connected():
            print("Database connection not available. Cannot log violation.")
            return False
            
        try:
            cursor = self.db_connection.cursor()
            
            # Insert or update student in the database
            if student_info:
                cursor.execute("""
                    INSERT INTO students (student_id, name, section, registered_date)
                    VALUES (%s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE 
                        name = VALUES(name),
                        section = VALUES(section)
                """, (
                    student_info['student_id'],
                    student_info['name'],
                    student_info['section'],
                    datetime.now()
                ))
                
            # Insert violation into database
            cursor.execute("""
                INSERT INTO violations (person_id, student_id, student_name, section, violation_time, confidence, image_path)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (
                person_id,
                student_info['student_id'] if student_info else None,
                student_info['name'] if student_info else None,
                student_info['section'] if student_info else None,
                datetime.now(),
                confidence,
                image_path
            ))
            
            self.db_connection.commit()
            print("Violation logged to database")
            
        except Error as e:
            print(f"Error logging violation to database: {e}")
    
    def run_tracker(self):
        """Main tracking loop"""
        self.initialize_database()
        
        cap = cv2.VideoCapture(0)  # Use webcam
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        # Setup window
        self.setup_window()
        
        print("Enhanced Hair Tracker Started!")
        print("Controls:")
        
        # Generate person summary for the report
        person_summary = {}
        for person_id, person_data in self.tracked_persons.items():
            person_summary[str(person_id)] = {
                'first_seen': person_data['first_seen'].isoformat(),
                'total_violation_time': person_data['total_violation_time']
            }
        
        report = {
            'total_violations': len(self.violations),
            'total_persons_tracked': len(self.tracked_persons),
            'person_summary': person_summary,
            'violations': self.violations,
            'generated_at': datetime.now().isoformat(),
            'system_info': {
                'detection_sensitivity': self.detection_sensitivity,
                'violation_cooldown': self.violation_cooldown,
                'is_calibrated': self.is_calibrated
            }
        }
        
        try:
            with open(filename, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"Enhanced report saved to {filename}")
            print(f"Total violations: {len(self.violations)}")
            print(f"Persons tracked: {len(self.tracked_persons)}")
        except Exception as e:
            print(f"Error saving report: {e}")
    
    def __del__(self):
        """Clean up database connection when object is destroyed"""
        if hasattr(self, 'db_connection') and self.db_connection and self.db_connection.is_connected():
            self.db_connection.close()
            print("Database connection closed")

def main():
    """Main function to run the enhanced hair tracker"""
    tracker = HairTracker()
    
    print("=" * 60)
    print("ENHANCED HAIR TRACKER - Multi-Person Eyebrow Violation Detection")
    print("=" * 60)
    print("This system detects when hair touches eyebrows for multiple people")
    print("and records violations with timestamps and person identification.")
    print("Features:")
    print("  • Multi-person tracking with bounding boxes")
    print("  • Individual violation counting per person")
    print("  • Hair color calibration")
    print("  • Real-time confidence scoring")
    print("  • Comprehensive reporting")
    print("=" * 60)
    
    try:
        tracker.run_tracker()
    except KeyboardInterrupt:
        print("\nTracker stopped by user")
    except Exception as e:
        print(f"Error running tracker: {e}")
    finally:
        if tracker.violations:
            print(f"\nSession Summary:")
            print(f"Total violations recorded: {len(tracker.violations)}")
            print(f"Persons tracked: {len(tracker.tracked_persons)}")
            for person_id, person_data in tracker.tracked_persons.items():
                print(f"Person {person_id}: {person_data['violations']} violations")
            tracker.save_report()

if __name__ == "__main__":
    main()

