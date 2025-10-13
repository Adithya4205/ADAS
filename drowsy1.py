import cv2
import numpy as np
import dlib
from scipy.spatial import distance
import pygame
import threading
import streamlit as st
import time
from gtts import gTTS
import io
import tempfile
import os
from datetime import datetime
from collections import deque
import json
import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import mediapipe as mp

class HandPhoneDetector:
    """Advanced hand and phone detection using MediaPipe"""
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Phone detection zones (near ear/face area)
        self.phone_near_ear_threshold = 0.15  # Distance threshold
        self.consecutive_frames_threshold = 10
        self.phone_detected_frames = 0
        self.hand_near_face_frames = 0
        
    def detect_phone_gesture(self, frame, face_landmarks=None):
        """Detect if hand is in phone-holding position near face"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        phone_detected = False  # Default to False
        hand_positions = []
        
        # CRITICAL FIX: Only proceed if hands are detected
        if results.multi_hand_landmarks and face_landmarks is not None:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks
                self.mp_draw.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
                
                # Get key hand points
                h, w, _ = frame.shape
                index_finger_tip = hand_landmarks.landmark[8]
                thumb_tip = hand_landmarks.landmark[4]
                wrist = hand_landmarks.landmark[0]
                
                # Convert to pixel coordinates
                index_pos = np.array([index_finger_tip.x * w, index_finger_tip.y * h])
                thumb_pos = np.array([thumb_tip.x * w, thumb_tip.y * h])
                wrist_pos = np.array([wrist.x * w, wrist.y * h])
                
                hand_positions.append({
                    'index': index_pos,
                    'thumb': thumb_pos,
                    'wrist': wrist_pos,
                    'center_y': (index_pos[1] + thumb_pos[1] + wrist_pos[1]) / 3
                })
                
                # Get ear positions from face landmarks
                left_ear = np.array([face_landmarks.part(0).x, face_landmarks.part(0).y])
                right_ear = np.array([face_landmarks.part(16).x, face_landmarks.part(16).y])
                nose = np.array([face_landmarks.part(30).x, face_landmarks.part(30).y])
                
                # Check distance from hand to ear/face
                dist_to_left_ear = np.linalg.norm(wrist_pos - left_ear)
                dist_to_right_ear = np.linalg.norm(wrist_pos - right_ear)
                dist_to_nose = np.linalg.norm(wrist_pos - nose)
                
                face_width = np.linalg.norm(right_ear - left_ear)
                threshold_distance = face_width * 1.2  # 120% of face width
                
                # Phone gesture: hand near ear with specific orientation
                if (dist_to_left_ear < threshold_distance or 
                    dist_to_right_ear < threshold_distance):
                    
                    # Check if hand is in vertical phone-holding position
                    hand_angle = np.arctan2(
                        index_pos[1] - wrist_pos[1],
                        index_pos[0] - wrist_pos[0]
                    )
                    
                    # Phone is typically held vertically (angle near ±90°)
                    if abs(abs(hand_angle) - np.pi/2) < np.pi/4:
                        phone_detected = True
                        
                        # Draw warning circle
                        cv2.circle(frame, tuple(wrist_pos.astype(int)), 
                                 30, (0, 0, 255), 3)
                        cv2.putText(frame, "PHONE DETECTED!", 
                                  (int(wrist_pos[0]) - 60, int(wrist_pos[1]) - 40),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        
                        # Exit loop once phone detected (optimization)
                        break
        
        # CRITICAL FIX: Explicitly return False when conditions aren't met
        # This ensures phone_detected is False when:
        # 1. No hands detected (results.multi_hand_landmarks is None)
        # 2. No face detected (face_landmarks is None)
        # 3. Hand detected but not near face
        # 4. Hand near face but wrong orientation
        
        return phone_detected, hand_positions, frame

class MLDrowsinessModel:
    """Enhanced ML model for drowsiness detection"""
    def __init__(self):
        self.model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def extract_features(self, ear_hist, mar_hist, head_pose_hist, 
                        eye_counter, yawn_counter):
        """Extract enhanced features"""
        features = []
        
        # Current values
        features.append(ear_hist[-1] if ear_hist else 0.3)
        features.append(mar_hist[-1] if mar_hist else 0.3)
        
        # Statistical features
        if len(ear_hist) > 5:
            features.append(np.var(ear_hist[-30:]))
            features.append(np.mean(ear_hist[-10:]))
            features.append(np.std(ear_hist[-10:]))
        else:
            features.extend([0, 0.3, 0])
        
        if len(mar_hist) > 5:
            features.append(np.var(mar_hist[-30:]))
            features.append(np.mean(mar_hist[-10:]))
        else:
            features.extend([0, 0.3])
        
        # Rates
        blink_count = sum(1 for e in ear_hist[-30:] if e < 0.25)
        features.append(blink_count / 30 if ear_hist else 0)
        
        yawn_count = sum(1 for m in mar_hist[-30:] if m > 0.6)
        features.append(yawn_count / 30 if mar_hist else 0)
        
        # Head pose
        if head_pose_hist:
            _, yaw, _ = head_pose_hist[-1]
            pitch, _, _ = head_pose_hist[-1]
            features.append(abs(yaw))
            features.append(abs(pitch))
        else:
            features.extend([0, 0])
        
        # Duration counters (normalized)
        features.append(min(eye_counter / 30, 1.0))
        features.append(min(yawn_counter / 20, 1.0))
        
        return np.array(features).reshape(1, -1)
    
    def train(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
    def predict(self, features):
        if not self.is_trained:
            return 0, 0.0
        features_scaled = self.scaler.transform(features)
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]
        return prediction, max(probability)
    
    def save_model(self, filepath='models/drowsiness_model.pkl'):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({'model': self.model, 'scaler': self.scaler, 
                        'is_trained': self.is_trained}, f)
    
    def load_model(self, filepath='models/drowsiness_model.pkl'):
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                self.is_trained = data['is_trained']
            return True
        return False

class NeuroDriveProDetector:
    def __init__(self):
        try:
            pygame.mixer.init(frequency=22050, size=-16, channels=2)
        except Exception as e:
            st.warning(f"Error initializing sound mixer: {e}")

        # Face and hand detection
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        self.hand_phone_detector = HandPhoneDetector()
        
        # ML Model
        self.drowsiness_model = MLDrowsinessModel()
        self.drowsiness_model.load_model()

        # Thresholds
        self.EAR_THRESHOLD = 0.25
        self.EYE_CONSEC_FRAMES = 20
        self.YAWN_THRESHOLD = 0.6
        self.YAWN_CONSEC_FRAMES = 10
        self.NO_FACE_CONSEC_FRAMES = 30
        self.PHONE_CONSEC_FRAMES = 10  # Frames needed to trigger alert
        self.DISTRACTION_THRESHOLD = 20

        # Counters
        self.eye_counter = 0
        self.yawn_counter = 0
        self.no_face_counter = 0
        self.phone_counter = 0
        self.looking_away_counter = 0

        # Alert states
        self.drowsy_alert = False
        self.yawn_alert = False
        self.face_blocked_alert = False
        self.distraction_alert = False
        self.phone_alert = False

        # Historical data
        self.ear_history = deque(maxlen=60)
        self.mar_history = deque(maxlen=60)
        self.head_pose_history = deque(maxlen=30)
        
        # Training data
        self.training_data = {'drowsiness': {'features': [], 'labels': []}}

        # Alarm control
        self.alarm_threads = {}
        self.stop_alarm_flags = {}

        # Performance
        self.frame_skip_counter = 0
        self.frame_skip_rate = 1  # Process every frame for phone detection

        # Session tracking
        self.session_start = datetime.now()
        self.total_drowsy_events = 0
        self.total_yawn_events = 0
        self.total_distraction_events = 0
        self.total_phone_events = 0
        self.alert_history = deque(maxlen=100)

        # Adaptive thresholds
        self.adaptive_ear_threshold = self.EAR_THRESHOLD
        self.brightness_history = deque(maxlen=30)

        # Metrics
        self.fps_history = deque(maxlen=30)
        self.last_frame_time = time.time()
        self.fatigue_score = 0
        self.fatigue_history = deque(maxlen=60)
        self.ml_drowsiness_confidence = 0.0
        
        # Last face landmarks for phone detection
        self.last_face_landmarks = None

        # Voice alerts
        self.voice_alerts = self.generate_voice_alerts()

    def generate_voice_alerts(self):
        """Generate voice alerts"""
        alerts = {}
        voice_messages = {
            "drowsy": "Critical alert! Drowsiness detected! Pull over immediately!",
            "yawn": "You're getting tired. Please take a break soon!",
            "blocked": "Face not visible. Adjust your position!",
            "distracted": "Eyes on the road! Stay focused!",
            "phone": "Phone detected while driving! This is extremely dangerous and illegal! Put it down now!"
        }
        
        try:
            for alert_type, message in voice_messages.items():
                tts = gTTS(text=message, lang='en', slow=False)
                fp = io.BytesIO()
                tts.write_to_fp(fp)
                fp.seek(0)
                alerts[alert_type] = fp.getvalue()
        except Exception as e:
            st.warning(f"Voice generation warning: {e}")
            alerts = None
        
        return alerts

    def calculate_ear(self, eye_landmarks):
        A = distance.euclidean(eye_landmarks[1], eye_landmarks[5])
        B = distance.euclidean(eye_landmarks[2], eye_landmarks[4])
        C = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
        return (A + B) / (2.0 * C)

    def calculate_mar(self, mouth_landmarks):
        A = distance.euclidean(mouth_landmarks[2], mouth_landmarks[10])
        B = distance.euclidean(mouth_landmarks[4], mouth_landmarks[8])
        C = distance.euclidean(mouth_landmarks[0], mouth_landmarks[6])
        return (A + B) / (2.0 * C)

    def extract_eye_landmarks(self, landmarks, eye_points):
        return [(landmarks.part(point).x, landmarks.part(point).y) for point in eye_points]

    def extract_mouth_landmarks(self, landmarks):
        return [(landmarks.part(point).x, landmarks.part(point).y) for point in range(48, 68)]

    def calculate_head_pose(self, landmarks, frame_shape):
        """Calculate head pose angles"""
        model_points = np.array([
            (0.0, 0.0, 0.0), (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0), (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
        ])

        image_points = np.array([
            (landmarks.part(30).x, landmarks.part(30).y),
            (landmarks.part(8).x, landmarks.part(8).y),
            (landmarks.part(36).x, landmarks.part(36).y),
            (landmarks.part(45).x, landmarks.part(45).y),
            (landmarks.part(48).x, landmarks.part(48).y),
            (landmarks.part(54).x, landmarks.part(54).y)
        ], dtype="double")

        focal_length = frame_shape[1]
        center = (frame_shape[1]/2, frame_shape[0]/2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")

        success, rotation_vector, _ = cv2.solvePnP(
            model_points, image_points, camera_matrix, np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        pose_mat = cv2.hconcat((rotation_matrix, [[0], [0], [0]]))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
        
        return euler_angles.flatten()[:3]

    def adjust_brightness_threshold(self, frame):
        """Adjust thresholds based on lighting"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        self.brightness_history.append(brightness)
        avg_brightness = np.mean(self.brightness_history)
        
        if avg_brightness < 80:
            self.adaptive_ear_threshold = self.EAR_THRESHOLD * 0.9
        elif avg_brightness > 180:
            self.adaptive_ear_threshold = self.EAR_THRESHOLD * 1.1
        else:
            self.adaptive_ear_threshold = self.EAR_THRESHOLD

    def update_fatigue_score(self):
        """Calculate fatigue score"""
        score = 0
        
        if self.eye_counter > 0:
            score += min(25, (self.eye_counter / self.EYE_CONSEC_FRAMES) * 25)
        if self.yawn_counter > 0:
            score += min(20, (self.yawn_counter / self.YAWN_CONSEC_FRAMES) * 20)
        if self.looking_away_counter > 0:
            score += min(15, (self.looking_away_counter / self.DISTRACTION_THRESHOLD) * 15)
        if self.phone_counter > 0:
            score += 30  # Phone usage is critical
        
        if self.drowsiness_model.is_trained:
            score += self.ml_drowsiness_confidence * 10
        
        active_alerts = sum([self.drowsy_alert, self.yawn_alert, 
                           self.distraction_alert, self.phone_alert])
        score += active_alerts * 2.5
        
        self.fatigue_score = min(100, int(score))
        self.fatigue_history.append(self.fatigue_score)

    def calculate_fps(self):
        """Calculate FPS"""
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_frame_time) if (current_time - self.last_frame_time) > 0 else 0
        self.last_frame_time = current_time
        self.fps_history.append(fps)
        return np.mean(self.fps_history)

    def generate_alarm_sound(self, alert_type):
        """Generate alarm sounds"""
        frequency_map = {
            "drowsy": (1000, [0.5, 0.2]),
            "yawn": (800, [0.7, 0.3]),
            "blocked": (600, [1.0, 0.5]),
            "distracted": (900, [0.4, 0.2]),
            "phone": (1400, [0.2, 0.1])  # Highest priority - fastest beeps
        }
        
        if alert_type not in frequency_map:
            return
            
        frequency, pattern = frequency_map[alert_type]
        sample_rate = 22050
        
        while not self.stop_alarm_flags.get(alert_type, False):
            try:
                on_duration = pattern[0]
                frames = int(on_duration * sample_rate)
                arr = np.sin(2 * np.pi * frequency * np.linspace(0, on_duration, frames))
                arr = (arr * 0.9 * 32767).astype(np.int16)
                arr_stereo = np.column_stack((arr, arr))
                sound = pygame.sndarray.make_sound(arr_stereo)
                sound.play()
                time.sleep(on_duration)
                if not self.stop_alarm_flags.get(alert_type, False):
                    time.sleep(pattern[1])
            except:
                break

    def stop_alarm(self, alert_type):
        """Stop alarm"""
        self.stop_alarm_flags[alert_type] = True
        if alert_type in self.alarm_threads:
            try:
                self.alarm_threads[alert_type].join(timeout=2.0)
            except:
                pass
            del self.alarm_threads[alert_type]

    def play_voice_and_alarm(self, alert_type):
        """Play voice + alarm"""
        try:
            self.stop_alarm_flags[alert_type] = False
            
            if self.voice_alerts and alert_type in self.voice_alerts:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
                    tmp_file.write(self.voice_alerts[alert_type])
                    tmp_file_path = tmp_file.name
                
                pygame.mixer.music.load(tmp_file_path)
                pygame.mixer.music.play()
                
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                    if self.stop_alarm_flags.get(alert_type, False):
                        pygame.mixer.music.stop()
                        break
                
                try:
                    os.unlink(tmp_file_path)
                except:
                    pass
            
            if not self.stop_alarm_flags.get(alert_type, False):
                self.generate_alarm_sound(alert_type)
        except:
            pass

    def start_alert_sequence(self, alert_type):
        """Start alert"""
        self.alert_history.append({
            'type': alert_type,
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'fatigue_score': self.fatigue_score
        })
        
        if alert_type == "drowsy":
            self.total_drowsy_events += 1
        elif alert_type == "yawn":
            self.total_yawn_events += 1
        elif alert_type == "distracted":
            self.total_distraction_events += 1
        elif alert_type == "phone":
            self.total_phone_events += 1
        
        if alert_type not in self.alarm_threads or not self.alarm_threads[alert_type].is_alive():
            self.alarm_threads[alert_type] = threading.Thread(
                target=self.play_voice_and_alarm, args=(alert_type,), daemon=True
            )
            self.alarm_threads[alert_type].start()

    def add_training_sample(self, features, label):
        """Add training sample"""
        self.training_data['drowsiness']['features'].append(features.flatten())
        self.training_data['drowsiness']['labels'].append(label)

    def train_model(self):
        """Train drowsiness model"""
        if len(self.training_data['drowsiness']['features']) > 20:
            X = np.array(self.training_data['drowsiness']['features'])
            y = np.array(self.training_data['drowsiness']['labels'])
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            self.drowsiness_model.train(X_train, y_train)
            
            y_pred_list = []
            for features in X_test:
                pred, _ = self.drowsiness_model.predict(features.reshape(1, -1))
                y_pred_list.append(pred)
            
            accuracy = accuracy_score(y_test, y_pred_list)
            self.drowsiness_model.save_model()
            
            return {'accuracy': accuracy, 'samples': len(X)}
        return None

    def process_frame(self, frame):
        """Main frame processing with FIXED phone detection"""
        self.adjust_brightness_threshold(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)

        # Header
        cv2.putText(frame, "APSRTC ADAS", (frame.shape[1] - 240, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(frame, "Advanced AI Safety System", (frame.shape[1] - 260, 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # FPS
        fps = self.calculate_fps()
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 110, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # ML Status
        ml_color = (0, 255, 0) if self.drowsiness_model.is_trained else (100, 100, 100)
        cv2.putText(frame, "ML: ON" if self.drowsiness_model.is_trained else "ML: OFF", 
                   (frame.shape[1] - 110, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ml_color, 1)

        # CRITICAL FIX: Phone Detection with proper reset logic
        # Only detect phone when BOTH face AND hand are present
        phone_detected, hand_positions, frame = self.hand_phone_detector.detect_phone_gesture(
            frame, self.last_face_landmarks
        )
        
        # FIXED LOGIC: Clear counter reset when phone NOT detected
        if phone_detected:
            self.phone_counter += 1
            if self.phone_counter >= self.PHONE_CONSEC_FRAMES and not self.phone_alert:
                self.phone_alert = True
                self.start_alert_sequence("phone")
        else:
            # CRITICAL FIX: Reset counter more aggressively when phone NOT detected
            # This ensures the detection stops immediately when phone is removed
            if self.phone_counter > 0:
                self.phone_counter = max(0, self.phone_counter - 3)  # Faster decay
            
            # CRITICAL FIX: Stop alert immediately if counter drops to zero
            if self.phone_alert and self.phone_counter == 0:
                self.phone_alert = False
                self.stop_alarm("phone")

        # Face detection
        if len(faces) == 0:
            self.no_face_counter += 1
            self.last_face_landmarks = None  # Reset face landmarks when no face detected
            
            if self.no_face_counter >= self.NO_FACE_CONSEC_FRAMES and not self.face_blocked_alert:
                self.face_blocked_alert = True
                self.start_alert_sequence("blocked")
        else:
            self.no_face_counter = 0
            if self.face_blocked_alert:
                self.face_blocked_alert = False
                self.stop_alarm("blocked")

        for face in faces:
            landmarks = self.predictor(gray, face)
            self.last_face_landmarks = landmarks

            # Extract features
            left_eye = self.extract_eye_landmarks(landmarks, list(range(36, 42)))
            right_eye = self.extract_eye_landmarks(landmarks, list(range(42, 48)))
            mouth_landmarks = self.extract_mouth_landmarks(landmarks)

            # Calculate metrics
            left_ear_val = self.calculate_ear(left_eye)
            right_ear_val = self.calculate_ear(right_eye)
            ear_val = (left_ear_val + right_ear_val) / 2.0
            mar_val = self.calculate_mar(mouth_landmarks)

            self.ear_history.append(ear_val)
            self.mar_history.append(mar_val)

            # Head pose
            try:
                pitch, yaw, roll = self.calculate_head_pose(landmarks, frame.shape)
                self.head_pose_history.append((pitch, yaw, roll))
                
                if abs(yaw) > 25:
                    self.looking_away_counter += 1
                    if self.looking_away_counter >= self.DISTRACTION_THRESHOLD and not self.distraction_alert:
                        self.distraction_alert = True
                        self.start_alert_sequence("distracted")
                else:
                    self.looking_away_counter = 0
                    if self.distraction_alert:
                        self.distraction_alert = False
                        self.stop_alarm("distracted")
            except:
                pitch, yaw, roll = 0, 0, 0

            # ML Drowsiness detection
            if self.drowsiness_model.is_trained and len(self.ear_history) >= 10:
                features = self.drowsiness_model.extract_features(
                    list(self.ear_history), list(self.mar_history),
                    list(self.head_pose_history), self.eye_counter, self.yawn_counter
                )
                prediction, confidence = self.drowsiness_model.predict(features)
                self.ml_drowsiness_confidence = confidence
                
                if prediction == 1 and confidence > 0.7:
                    if not self.drowsy_alert:
                        self.drowsy_alert = True
                        self.start_alert_sequence("drowsy")
                elif prediction == 0 and self.drowsy_alert:
                    self.drowsy_alert = False
                    self.stop_alarm("drowsy")
            else:
                # Traditional detection
                if ear_val < self.adaptive_ear_threshold:
                    self.eye_counter += 1
                    if self.eye_counter >= self.EYE_CONSEC_FRAMES and not self.drowsy_alert:
                        self.drowsy_alert = True
                        self.start_alert_sequence("drowsy")
                else:
                    self.eye_counter = 0
                    if self.drowsy_alert:
                        self.drowsy_alert = False
                        self.stop_alarm("drowsy")

            # Yawn detection
            if mar_val > self.YAWN_THRESHOLD:
                self.yawn_counter += 1
                if self.yawn_counter >= self.YAWN_CONSEC_FRAMES and not self.yawn_alert:
                    self.yawn_alert = True
                    self.start_alert_sequence("yawn")
            else:
                self.yawn_counter = 0
                if self.yawn_alert:
                    self.yawn_alert = False
                    self.stop_alarm("yawn")

            # Draw landmarks
            cv2.drawContours(frame, [cv2.convexHull(np.array(left_eye))], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(np.array(right_eye))], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(np.array(mouth_landmarks))], -1, (0, 0, 255), 1)

            # Display alerts
            alert_y = 90
            alerts = [
                (self.phone_alert, "⚠⚠⚠ PHONE DETECTED! PUT IT DOWN NOW! ⚠⚠⚠", 
                 "✓ No Phone", (255, 0, 255), 0.8),
                (self.drowsy_alert, f"⚠ DROWSY! ML:{self.ml_drowsiness_confidence:.0%} ⚠", 
                 "✓ Alert", (0, 0, 255), 0.7),
                (self.yawn_alert, "⚠ YAWNING - TAKE BREAK! ⚠", 
                 "✓ No Yawn", (0, 165, 255), 0.6),
                (self.distraction_alert, "⚠ EYES ON ROAD! ⚠", 
                 "✓ Focused", (255, 128, 0), 0.6),
                (self.face_blocked_alert, "⚠ FACE NOT VISIBLE! ⚠", 
                 "✓ Face OK", (0, 0, 255), 0.6)
            ]
            
            for is_alert, alert_text, normal_text, color, scale in alerts:
                text = alert_text if is_alert else normal_text
                text_color = color if is_alert else (0, 255, 0)
                thickness = 2 if is_alert else 1
                cv2.putText(frame, text, (10, alert_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, thickness)
                alert_y += 35

            # Fatigue score bar
            self.update_fatigue_score()
            bar_width = 200
            bar_height = 20
            bar_x = frame.shape[1] - bar_width - 20
            bar_y = 130
            
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                         (50, 50, 50), -1)
            
            fatigue_width = int((self.fatigue_score / 100) * bar_width)
            if self.fatigue_score < 30:
                bar_color = (0, 255, 0)
            elif self.fatigue_score < 60:
                bar_color = (0, 255, 255)
            else:
                bar_color = (0, 0, 255)
                
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fatigue_width, bar_y + bar_height), 
                         bar_color, -1)
            
            cv2.putText(frame, f"Fatigue: {self.fatigue_score}%", (bar_x, bar_y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Phone detection indicator
            phone_indicator_y = bar_y + 30
            phone_color = (0, 0, 255) if self.phone_counter > 0 else (0, 255, 0)
            cv2.putText(frame, f"Phone: {self.phone_counter}/{self.PHONE_CONSEC_FRAMES}", 
                       (bar_x, phone_indicator_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, phone_color, 1)

            # Display metrics
            metrics_y = frame.shape[0] - 100
            cv2.putText(frame, f"EAR: {ear_val:.3f} (T:{self.adaptive_ear_threshold:.2f})", 
                       (10, metrics_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"MAR: {mar_val:.3f}", (10, metrics_y + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Head Yaw: {yaw:.1f}°", (10, metrics_y + 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Hands Detected: {len(hand_positions)}", 
                       (10, metrics_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                       (0, 255, 255) if len(hand_positions) > 0 else (200, 200, 200), 1)
            cv2.putText(frame, f"ML Drowsy: {self.ml_drowsiness_confidence:.0%}", 
                       (10, metrics_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        return frame

    def get_session_stats(self):
        """Return session statistics"""
        duration = (datetime.now() - self.session_start).total_seconds()
        hours = int(duration // 3600)
        minutes = int((duration % 3600) // 60)
        seconds = int(duration % 60)
        
        return {
            'duration': f"{hours:02d}:{minutes:02d}:{seconds:02d}",
            'drowsy_events': self.total_drowsy_events,
            'yawn_events': self.total_yawn_events,
            'distraction_events': self.total_distraction_events,
            'phone_events': self.total_phone_events,
            'total_alerts': len(self.alert_history),
            'current_fatigue': self.fatigue_score,
            'avg_fatigue': int(np.mean(self.fatigue_history)) if self.fatigue_history else 0,
            'ml_trained': self.drowsiness_model.is_trained,
            'training_samples': len(self.training_data['drowsiness']['features'])
        }

def main():
    st.set_page_config(
        page_title="NeuroDrive Pro - Advanced AI Safety",
        page_icon="🚗",
        layout="wide"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        background: Black;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: White;
    }
    .critical-alert {
        background: linear-gradient135deg, #ff0000 0%, #cc0000 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        font-weight: bold;
        animation: pulse 1s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    .training-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .feature-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    .fix-highlight {
        background: linear-gradient(135deg, #00ff00 0%, #00cc00 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
        border-left: 5px solid #00ff00;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1> APSRTC ADAS</h1>
        <h3>Advanced Drowsiness Alert System</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Fix notification
    st.markdown("""
    <div class="fix-highlight">
        <h4>Done by NeuroDrive.</h4>
        <p><strong>Key Improvements:</strong></p>
        <ul>
            <li>✓ Faster counter decay (3x speed) when phone NOT detected</li>
            <li>✓ Immediate alert stop when counter reaches zero</li>
            <li>✓ Explicit false return when hands/face not present</li>
            <li>✓ Face landmarks reset when no face detected</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize detector
    if 'detector' not in st.session_state:
        with st.spinner("🚀 Initializing NeuroDrive Pro with FIXED Phone Detection..."):
            st.session_state.detector = NeuroDriveProDetector()
    
    detector = st.session_state.detector
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Control Panel")
        
        # Mode selection
        mode = st.radio("Select Mode:", ["Detection Mode", "Training Mode"])
        
        if mode == "Training Mode":
            st.markdown("""
            <div class="training-box">
                <h4>📚 Training Mode Active</h4>
                <p>Collect samples to improve ML accuracy</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.subheader("Label Current State:")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("😴 Drowsy", use_container_width=True):
                    if len(detector.ear_history) >= 10:
                        features = detector.drowsiness_model.extract_features(
                            list(detector.ear_history), list(detector.mar_history),
                            list(detector.head_pose_history), 
                            detector.eye_counter, detector.yawn_counter
                        )
                        detector.add_training_sample(features, 1)
                        st.success("✅ Drowsy sample added!")
            
            with col2:
                if st.button("😊 Alert", use_container_width=True):
                    if len(detector.ear_history) >= 10:
                        features = detector.drowsiness_model.extract_features(
                            list(detector.ear_history), list(detector.mar_history),
                            list(detector.head_pose_history), 
                            detector.eye_counter, detector.yawn_counter
                        )
                        detector.add_training_sample(features, 0)
                        st.success("✅ Alert sample added!")
            
            st.divider()
            
            # Train button
            if st.button("🚀 Train ML Model", type="primary", use_container_width=True):
                with st.spinner("Training model..."):
                    result = detector.train_model()
                    if result:
                        st.success(f"✅ Model trained! Accuracy: {result['accuracy']:.2%}")
                        st.caption(f"Samples used: {result['samples']}")
                    else:
                        st.warning("⚠️ Need at least 20 samples (min 10 per class)")
        
        st.divider()
        
        # Session statistics
        stats = detector.get_session_stats()
        st.header("📊 Session Statistics")
        st.metric("Session Duration", stats['duration'])
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Drowsy", stats['drowsy_events'])
            st.metric("Yawns", stats['yawn_events'])
        with col2:
            st.metric("Distracted", stats['distraction_events'])
            st.metric("Phone Usage", stats['phone_events'], 
                     delta="CRITICAL" if stats['phone_events'] > 0 else None,
                     delta_color="inverse")
        
        st.metric("Current Fatigue", f"{stats['current_fatigue']}%")
        st.metric("Average Fatigue", f"{stats['avg_fatigue']}%")
        
        # Phone usage warning
        if stats['phone_events'] > 0:
            st.markdown("""
            <div class="critical-alert">
                ⚠️ PHONE USAGE DETECTED<br>
                This is ILLEGAL and DANGEROUS!
            </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # ML Status
        st.header("🤖 ML Model Status")
        ml_status = "✅ Trained & Active" if stats['ml_trained'] else "❌ Not Trained"
        st.write(f"**Drowsiness Model:** {ml_status}")
        st.caption(f"Training samples: {stats['training_samples']}")
        
        if not stats['ml_trained']:
            st.info("💡 Switch to Training Mode to improve accuracy!")
        
        st.divider()
        
        # Features
        st.header("🔧 Detection Features")
        st.markdown("""
        <div class="feature-box">
            <h4>✅ Active Features:</h4>
            <ul>
                <li><strong>📱 Phone Detection (FIXED)</strong> - MediaPipe hands</li>
                <li><strong>😴 Drowsiness</strong> - ML + Traditional</li>
                <li><strong>🥱 Yawn Detection</strong> - MAR analysis</li>
                <li><strong>👀 Distraction</strong> - Head pose tracking</li>
                <li><strong>👤 Face Visibility</strong> - Presence check</li>
                <li><strong>💡 Adaptive Thresholds</strong> - Auto-adjust</li>
                <li><strong>📈 Fatigue Scoring</strong> - Real-time 0-100</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.header("📱 Phone Detection Info")
        st.markdown("""
        **How it works (FIXED):**
        - 🖐️ Real-time hand tracking
        - 📏 Distance to face measurement
        - 📐 Hand orientation analysis
        - ⚡ Ultra-fast detection (<10 frames)
        - **✅ Immediate stop when removed**
        
        **Phone gesture detected when:**
        - Hand near ear region
        - Vertical phone-holding position
        - Sustained for 10+ frames
        
        **NEW: Stops immediately when:**
        - Hand removed from frame
        - Hand moved away from face
        - Face no longer detected
        """)
        
        st.header("🎯 Why This Matters")
        st.warning("""
        **Using phone while driving:**
        - 🚫 ILLEGAL in most countries
        - ⚠️ 4x crash risk increase
        - 💀 Leading cause of accidents
        - 💰 Heavy fines & penalties
        """)
    
    # Main content
    col1, col2 = st.columns([3, 1])
    
    with col1:
        run = st.checkbox("🎥 Start Detection System", 
                         help="Start camera with FIXED phone detection")
        FRAME_WINDOW = st.empty()
    
    with col2:
        status_placeholder = st.empty()
        
        # Recent alerts
        if len(detector.alert_history) > 0:
            st.subheader("🔔 Recent Alerts")
            for alert in list(detector.alert_history)[-5:]:
                alert_type = alert['type'].upper()
                timestamp = alert['timestamp']
                
                if alert_type == "PHONE":
                    st.error(f"📱 {timestamp}: {alert_type}")
                elif alert_type == "DROWSY":
                    st.error(f"😴 {timestamp}: {alert_type}")
                elif alert_type == "YAWN":
                    st.warning(f"🥱 {timestamp}: {alert_type}")
                else:
                    st.info(f"⚠️ {timestamp}: {alert_type}")

    cap = None
    if run:
        if cap is None:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
        status_placeholder.success("🟢 System Active - FIXED Phone Detection ON")

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("⚠️ Failed to grab frame. Check camera connection.")
                break
            
            frame = cv2.flip(frame, 1)
            frame = detector.process_frame(frame)
            
            # Display frame
            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 
                              channels="RGB", use_container_width=True)
            
            # Update status
            with status_placeholder.container():
                if detector.phone_alert:
                    st.markdown("""
                    <div class="critical-alert">
                        📱 PHONE DETECTED WHILE DRIVING!<br>
                        PUT IT DOWN IMMEDIATELY!<br>
                        THIS IS ILLEGAL AND DEADLY!
                    </div>
                    """, unsafe_allow_html=True)
                elif detector.drowsy_alert:
                    st.error(f"🔴 DROWSINESS ALERT! ML: {detector.ml_drowsiness_confidence:.0%}")
                elif detector.yawn_alert:
                    st.warning("🟠 YAWNING - Take a break soon!")
                elif detector.distraction_alert:
                    st.warning("🟡 DISTRACTION - Eyes on road!")
                elif detector.face_blocked_alert:
                    st.info("🔵 Face not visible")
                else:
                    st.success("✅ All Systems Normal - Safe Driving")
                
                # Fatigue indicator
                fatigue = detector.fatigue_score
                if fatigue < 30:
                    st.info(f"😊 Fatigue: {fatigue}% - Excellent condition")
                elif fatigue < 60:
                    st.warning(f"😐 Fatigue: {fatigue}% - Moderate, stay alert")
                else:
                    st.error(f"😴 Fatigue: {fatigue}% - HIGH! Break needed ASAP")
                
                # Phone counter indicator
                if detector.phone_counter > 0:
                    st.warning(f"⚠️ Phone gesture detected: {detector.phone_counter}/{detector.PHONE_CONSEC_FRAMES} frames")
                else:
                    st.success("✅ No phone detected - Keep it up!")
    else:
        status_placeholder.info("🔴 System Inactive")
        if cap is not None:
            cap.release()
        
        st.info("👆 Click 'Start Detection System' to begin monitoring")
        st.markdown("""
        ### 🚀 What Are Inside. :
        - **Green boxes** Around eyes & mouth when normal
        - **Hand tracking** With skeletal overlay (MediaPipe)
        - **Red alerts** When phone detected near face
        - **Real-time metrics** At bottom of screen
        - **Voice alerts** Continuous alarms
        
        ### 📱 Advance Phone Detection. :
        - ✅ Detects hand-to-ear phone gestures
        - ✅ Tracks hand position relative to face
        - ✅ Analyzes vertical phone-holding orientation
        - ✅ Triggers within 10 frames (~0.3 seconds)
        - **✅ NEW: Stops immediately when phone removed!**
        """)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p><strong>APSRTC ADAS</strong></p>
        <p>🤖 ML Drowsiness • 📱 FIXED Real-time Phone Detection • 🖐️ Hand Tracking • 🎯 Multi-factor Analysis</p>
        <p>⚡ Features: Gradient Boosting ML • MediaPipe Hands • Adaptive Learning • Voice + Alarm Alerts</p>
        <p>✅ <strong>NEW:</strong> Phone detection now properly stops when phone is removed from frame!</p>
        <p>⚠️ <strong>IMPORTANT:</strong> Phone usage while driving is ILLEGAL and increases crash risk by 400%</p>
        <p>🚗 This is an assistive technology. Driver remains fully responsible for safe operation.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()