import cv2
import numpy as np
import torch
from flask import Flask, render_template, Response, jsonify, request
import threading
import time
from collections import defaultdict, deque
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Detection:
    """Detection data structure"""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int

@dataclass
class TrackedObject:
    """Tracked object data structure"""
    track_id: int
    bbox: Tuple[int, int, int, int]
    confidence: float
    class_id: int
    center: Tuple[int, int]

class SimpleByteTracker:
    """Simplified ByteTrack implementation for CPU"""
    
    def __init__(self, frame_rate=30, track_thresh=0.5, track_buffer=30, match_thresh=0.8):
        self.frame_rate = frame_rate
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        
        self.tracked_objects = {}
        self.lost_objects = {}
        self.removed_objects = {}
        
        self.frame_id = 0
        self.track_id_count = 0
        
    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        """Update tracker with new detections"""
        self.frame_id += 1
        
        # Convert detections to tracklets
        detections_high = [det for det in detections if det.confidence >= self.track_thresh]
        detections_low = [det for det in detections if det.confidence < self.track_thresh]
        
        # Get predictions from existing tracks
        for track_id in list(self.tracked_objects.keys()):
            self.tracked_objects[track_id]['frames_since_update'] += 1
        
        # Match high confidence detections
        matched_tracks, unmatched_dets, unmatched_tracks = self._associate_detections_to_tracks(
            detections_high, list(self.tracked_objects.keys())
        )
        
        # Update matched tracks
        for track_id, det_idx in matched_tracks:
            det = detections_high[det_idx]
            self._update_track(track_id, det)
        
        # Handle unmatched tracks
        for track_id in unmatched_tracks:
            if self.tracked_objects[track_id]['frames_since_update'] > self.track_buffer:
                self._remove_track(track_id)
            else:
                # Move to lost
                if track_id not in self.lost_objects:
                    self.lost_objects[track_id] = self.tracked_objects[track_id]
                    del self.tracked_objects[track_id]
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            det = detections_high[det_idx]
            self._create_new_track(det)
        
        # Return active tracked objects
        result = []
        for track_id, track_data in self.tracked_objects.items():
            if track_data['frames_since_update'] == 0:  # Only return updated tracks
                x1, y1, x2, y2 = track_data['bbox']
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                result.append(TrackedObject(
                    track_id=track_id,
                    bbox=track_data['bbox'],
                    confidence=track_data['confidence'],
                    class_id=track_data['class_id'],
                    center=(center_x, center_y)
                ))
        
        return result
    
    def _associate_detections_to_tracks(self, detections: List[Detection], track_ids: List[int]):
        """Associate detections to existing tracks using IoU"""
        if len(detections) == 0:
            return [], [], track_ids
        if len(track_ids) == 0:
            return [], list(range(len(detections))), []
        
        # Compute IoU matrix
        iou_matrix = np.zeros((len(track_ids), len(detections)))
        for t, track_id in enumerate(track_ids):
            for d, det in enumerate(detections):
                iou_matrix[t, d] = self._compute_iou(
                    self.tracked_objects[track_id]['bbox'], det.bbox
                )
        
        # Simple greedy matching
        matched_tracks = []
        matched_detections = set()
        matched_track_ids = set()
        
        # Sort by IoU (highest first)
        matches = []
        for t in range(len(track_ids)):
            for d in range(len(detections)):
                if iou_matrix[t, d] > self.match_thresh:
                    matches.append((iou_matrix[t, d], t, d))
        
        matches.sort(reverse=True)
        
        for iou_score, t, d in matches:
            if t not in matched_track_ids and d not in matched_detections:
                matched_tracks.append((track_ids[t], d))
                matched_detections.add(d)
                matched_track_ids.add(t)
        
        unmatched_dets = [d for d in range(len(detections)) if d not in matched_detections]
        unmatched_tracks = [track_ids[t] for t in range(len(track_ids)) if t not in matched_track_ids]
        
        return matched_tracks, unmatched_dets, unmatched_tracks
    
    def _compute_iou(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """Compute IoU between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _update_track(self, track_id: int, detection: Detection):
        """Update existing track with new detection"""
        self.tracked_objects[track_id].update({
            'bbox': detection.bbox,
            'confidence': detection.confidence,
            'class_id': detection.class_id,
            'frames_since_update': 0
        })
    
    def _create_new_track(self, detection: Detection):
        """Create new track from detection"""
        self.track_id_count += 1
        track_id = self.track_id_count
        
        self.tracked_objects[track_id] = {
            'bbox': detection.bbox,
            'confidence': detection.confidence,
            'class_id': detection.class_id,
            'frames_since_update': 0,
            'start_frame': self.frame_id
        }
    
    def _remove_track(self, track_id: int):
        """Remove track completely"""
        if track_id in self.tracked_objects:
            self.removed_objects[track_id] = self.tracked_objects[track_id]
            del self.tracked_objects[track_id]
        if track_id in self.lost_objects:
            del self.lost_objects[track_id]

class RTDETRDetector:
    """RT-DETR object detector with human filtering"""
    
    # COCO class names - we'll filter out human-related classes
    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
        'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
        'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
        'toothbrush'
    ]
    
    # Classes to exclude (human-related)
    EXCLUDED_CLASSES = {'person'}  # Add more if needed
    
    def __init__(self, confidence_threshold=0.5):
        self.confidence_threshold = confidence_threshold
        self.device = torch.device('cpu')
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load RT-DETR model"""
        try:
            # Using YOLOv8 as RT-DETR alternative for simplicity
            # In production, you would use actual RT-DETR
            from ultralytics import YOLO
            self.model = YOLO('yolov8n.pt')  # Lightweight model for CPU
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            # Fallback to mock detector for demo
            self.model = None
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect objects in frame, excluding human-related classes"""
        if self.model is None:
            return []
        
        try:
            results = self.model(frame, verbose=False)
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        confidence = float(box.conf[0])
                        if confidence < self.confidence_threshold:
                            continue
                        
                        class_id = int(box.cls[0])
                        class_name = self.COCO_CLASSES[class_id] if class_id < len(self.COCO_CLASSES) else 'unknown'
                        
                        # Skip human-related classes
                        if class_name in self.EXCLUDED_CLASSES:
                            continue
                        
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        detections.append(Detection(
                            bbox=(int(x1), int(y1), int(x2), int(y2)),
                            confidence=confidence,
                            class_id=class_id
                        ))
            
            return detections
        
        except Exception as e:
            logger.error(f"Detection error: {e}")
            return []

class LineCrossingCounter:
    """Handles direction-based counting with line crossing detection"""

    def __init__(self, line_position_ratio=0.5):
        self.line_position_ratio = line_position_ratio
        self.object_states = {}  # track_id -> 'left' or 'right'
        self.count = 0
        self.lock = threading.Lock()

    def update(self, tracked_objects: List[TrackedObject], frame_width: int):
        """Update counter with tracked objects"""
        line_x = int(frame_width * self.line_position_ratio)
        current_track_ids = set()

        with self.lock:
            for obj in tracked_objects:
                track_id = obj.track_id
                center_x = obj.center[0]
                current_track_ids.add(track_id)

                # Determine current position relative to the line
                current_position = 'right' if center_x > line_x else 'left'

                # If we've seen this object before, check for crossing
                if track_id in self.object_states:
                    previous_position = self.object_states[track_id]
                    if current_position != previous_position:
                        # Left to Right crossing
                        if previous_position == 'left' and current_position == 'right':
                            self.count += 1
                            logger.info(f"Object {track_id} crossed left to right. Total count: {self.count}")
                        # Right to Left crossing
                        elif previous_position == 'right' and current_position == 'left':
                            self.count -= 1
                            logger.info(f"Object {track_id} crossed right to left. Total count: {self.count}")
                
                # Update the object's current position
                self.object_states[track_id] = current_position

            # Clean up old objects that are no longer tracked
            lost_ids = set(self.object_states.keys()) - current_track_ids
            for track_id in lost_ids:
                del self.object_states[track_id]

    def reset_count(self):
        """Reset counter and tracking state"""
        with self.lock:
            self.count = 0
            self.object_states.clear()
            logger.info("Counter reset")
    
    def get_count(self) -> int:
        """Get current count thread-safely"""
        with self.lock:
            return self.count

class VideoProcessor:
    """Main video processing pipeline"""
    
    def __init__(self):
        self.detector = RTDETRDetector()
        self.tracker = SimpleByteTracker()
        self.counter = LineCrossingCounter()
        
        self.cap = None
        self.frame = None
        self.annotated_frame = None
        self.is_running = False
        self.lock = threading.Lock()
        
    def start_capture(self, source=0):
        """Start video capture"""
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not self.cap.isOpened():
            logger.error("Failed to open camera")
            return False
        
        self.is_running = True
        threading.Thread(target=self._process_video, daemon=True).start()
        return True
    
    def stop_capture(self):
        """Stop video capture"""
        self.is_running = False
        if self.cap:
            self.cap.release()
    
    def _process_video(self):
        """Main video processing loop"""
        frame_id = 0
        
        while self.is_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            # Flip the frame horizontally
            frame = cv2.flip(frame, 1)
            
            frame_id += 1
            
            # Object detection
            detections = self.detector.detect(frame)
            
            # Object tracking
            tracked_objects = self.tracker.update(detections)
            
            # Line crossing counting
            self.counter.update(tracked_objects, frame.shape[1])
            
            # Create annotated frame
            annotated = self._annotate_frame(frame, tracked_objects)
            
            # Update shared frame
            with self.lock:
                self.frame = frame.copy()
                self.annotated_frame = annotated
            
            time.sleep(0.03)  # ~30 FPS
    
    def _annotate_frame(self, frame: np.ndarray, tracked_objects: List[TrackedObject]) -> np.ndarray:
        """Annotate frame with detections, tracks, and UI elements"""
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        
        # Draw virtual line
        line_x = int(w * self.counter.line_position_ratio)
        cv2.line(annotated, (line_x, 0), (line_x, h), (0, 255, 255), 3)
        
        # Draw tracked objects
        for obj in tracked_objects:
            x1, y1, x2, y2 = obj.bbox
            
            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Object ID and confidence
            label = f"ID:{obj.track_id} ({obj.confidence:.2f})"
            cv2.putText(annotated, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Center point
            cv2.circle(annotated, obj.center, 5, (0, 0, 255), -1)
        
        # Draw count
        count_text = f"Count: {self.counter.get_count()}"
        cv2.putText(annotated, count_text, (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(annotated, count_text, (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        
        # Draw line label
        cv2.putText(annotated, "Counting Line", (line_x + 10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return annotated
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Get current annotated frame"""
        with self.lock:
            return self.annotated_frame.copy() if self.annotated_frame is not None else None
    
    def get_count(self) -> int:
        """Get current count"""
        return self.counter.get_count()
    
    def reset_count(self):
        """Reset counter"""
        self.counter.reset_count()

# Flask Application
app = Flask(__name__)
video_processor = VideoProcessor()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    def generate():
        while True:
            frame = video_processor.get_frame()
            if frame is not None:
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.03)  # ~30 FPS
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/count')
def get_count():
    """Get current count"""
    return jsonify({'count': video_processor.get_count()})

@app.route('/reset', methods=['POST'])
def reset_count():
    """Reset counter"""
    video_processor.reset_count()
    return jsonify({'status': 'success', 'count': 0})

@app.route('/status')
def get_status():
    """Get system status"""
    return jsonify({
        'status': 'running' if video_processor.is_running else 'stopped',
        'count': video_processor.get_count()
    })

if __name__ == '__main__':
    try:
        # Start video processing
        if video_processor.start_capture():
            logger.info("Starting Flask application...")
            app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
        else:
            logger.error("Failed to start video capture")
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        video_processor.stop_capture()