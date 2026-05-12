"""Flame Detection Camera Processor using YOLOv8.

This module handles real-time flame/fire detection from camera feeds,
with temporal persistence, alerts, and snapshot saving.
"""
import cv2
import time
import os
import threading
import math
import uuid
import logging
import json
import csv
from collections import defaultdict
from ultralytics import YOLO
import queue  # For thread-safe communication
import traceback
import winsound  # For beep alert

class FlameDetector:
    """ Handles YOLO detection for flames/fires. """
    def __init__(self, device, yolo_model_path, yolo_proposal_threshold, primary_flame_classes):
        try:
            self.device = device
            self.yolo_model = YOLO(yolo_model_path)
            self.yolo_proposal_threshold = yolo_proposal_threshold
            self.primary_flame_classes = set(primary_flame_classes)
            self.yolo_class_names = self.yolo_model.names
            print(f"  [Detector] YOLO model '{yolo_model_path}' loaded successfully on device {self.device}.")

            if not any(cls in self.yolo_class_names.values() for cls in self.primary_flame_classes):
                print(f"  [Detector] Warning: Flame classes {self.primary_flame_classes} not found in YOLO model classes: {list(self.yolo_class_names.values())}")
        except Exception as e:
            print(f"  [Detector] CRITICAL: Error loading YOLO model: {e}")
            raise

    def detect(self, frame):
        """ Performs YOLO detection on a single frame. """
        detections = []
        annotated_frame = frame.copy()

        try:
            # use device and conf threshold explicitly; adapt parsing below as existing code expects
            results = self.yolo_model.predict(frame, device=self.device, conf=self.yolo_proposal_threshold, verbose=False)
            if results:
                for box in getattr(results[0], 'boxes', []):
                    class_id = int(box.cls[0])
                    class_name = self.yolo_class_names.get(class_id, f"cls{class_id}")
                    confidence = float(box.conf[0])
                    bbox = box.xyxy[0].tolist()
                    is_primary_flame = class_name in self.primary_flame_classes
                    detections.append({
                        "class": class_name,
                        "confidence": confidence,
                        "is_primary_flame": is_primary_flame,
                        "bbox": bbox
                    })

            # Annotate frame
            for det in detections:
                bbox = det["bbox"]
                x1, y1, x2, y2 = map(int, bbox)
                color = (0, 0, 255) if det["is_primary_flame"] else (255, 0, 0)  # Red for flames
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated_frame, f"{det['class']} {det['confidence']:.2f}",
                            (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        except Exception as e:
            print(f"  [Detector] Error during detection: {e}")
            traceback.print_exc()
            return [], frame

        return detections, annotated_frame


class DetectionPostProcessor:
    def __init__(self, config):
        self.cfg = config
        from collections import defaultdict
        self._persistence = defaultdict(int)

    def _area_ratio(self, bbox, fw, fh):
        x1,y1,x2,y2 = bbox
        return max(0, (x2-x1) * (y2-y1)) / float(max(1, fw * fh))

    def _aspect_ratio(self, bbox):
        x1,y1,x2,y2 = bbox
        w = max(1, x2 - x1); h = max(1, y2 - y1)
        return max(w/h, h/w)

    def filter_and_count(self, detections, frame):
        fh, fw = frame.shape[:2]
        output = []
        candidates = []

        for d in detections:
            cls = d.get("class", "").lower()
            conf = float(d.get("conf", d.get("confidence", 0.0)))

            if cls not in [c.lower() for c in self.cfg.PRIMARY_FLAME_CLASSES]:
                continue
            if conf < self.cfg.MIN_FLAME_CONFIDENCE:
                continue
            bbox = d.get("bbox", [0,0,0,0])
            ar = self._area_ratio(bbox, fw, fh)
            if ar < self.cfg.MIN_BBOX_AREA_RATIO or ar > self.cfg.MAX_BBOX_AREA_RATIO:
                continue
            elong = self._aspect_ratio(bbox)
            if elong < self.cfg.MIN_ELONGATION_RATIO:
                continue
            candidates.append(d)

        # multi-frame confirmation: require detection in at least PERSISTENCE_REQUIRED consecutive frames
        seen = set()
        for d in candidates:
            key = f"{d['class']}_{tuple(d['bbox'])}"
            self._persistence[key] += 1
            seen.add(key)
            if self._persistence[key] >= self.cfg.PERSISTENCE_REQUIRED:
                output.append(d)

        # decay
        for k in list(self._persistence.keys()):
            if k not in seen:
                self._persistence[k] = max(0, self._persistence[k] - 1)
                if self._persistence[k] == 0:
                    self._persistence.pop(k, None)
        return output


class CameraProcessor(threading.Thread):
    """ Threaded camera processor handling capture, detection, snapshots, and alert queue. """
    def __init__(self, camera_id, camera_source, config, alert_queue, frame_dict, frame_lock, shared_model=None):
        super().__init__()
        self.camera_id = camera_id
        self.camera_source = camera_source
        self.config = config
        self.alert_queue = alert_queue
        self.frame_dict = frame_dict
        self.frame_lock = frame_lock

        self.snapshot_dir = config.SNAPSHOT_DIR
        os.makedirs(self.snapshot_dir, exist_ok=True)

        # Initialize DetectionPostProcessor for temporal persistence
        self.dpp = DetectionPostProcessor(config)

        # persistence / debounce state
        self._persistence_counts = defaultdict(int)   # key -> consecutive frame count
        self._last_alert_time = defaultdict(lambda: 0.0)  # key -> last alert timestamp

        # Performance tuning
        self.enable_resizing = True
        self.detect_w = config.MODEL_INPUT_SIZE
        self.detect_h = config.MODEL_INPUT_SIZE
        self.enable_frame_skipping = True
        # For small/flashing flames (lighters), prefer no frame skipping by default
        self.detect_every_n_frames = int(getattr(config, "DETECT_EVERY_N_FRAMES", 1))

        # Mitigations for false positives (skin regions detected as fire)
        # Sensitivity defaults: lower thresholds to detect small/brief flames (e.g. lighter)
        if not hasattr(config, 'ALERT_CONF_THRESHOLD'):
            config.ALERT_CONF_THRESHOLD = 0.35
        else:
            # allow user-configured values but don't force overly high defaults
            config.ALERT_CONF_THRESHOLD = float(config.ALERT_CONF_THRESHOLD)

        # Allow very small bbox areas (small flame) by default; user can raise if false positives occur
        if not hasattr(config, 'MIN_BBOX_AREA_RATIO'):
            config.MIN_BBOX_AREA_RATIO = 0.0005
        else:
            config.MIN_BBOX_AREA_RATIO = float(config.MIN_BBOX_AREA_RATIO)

        # Relax elongation requirement: small flames may appear roundish
        if not hasattr(config, 'MIN_ELONGATION_RATIO'):
            config.MIN_ELONGATION_RATIO = 1.0
        else:
            config.MIN_ELONGATION_RATIO = float(config.MIN_ELONGATION_RATIO)

        # Set flame confidence threshold
        if not hasattr(config, 'MIN_FLAME_CONFIDENCE'):
            config.MIN_FLAME_CONFIDENCE = 0.25  # Match detection confidence
        else:
            config.MIN_FLAME_CONFIDENCE = float(config.MIN_FLAME_CONFIDENCE)

        # Set max bbox area ratio
        if not hasattr(config, 'MAX_BBOX_AREA_RATIO'):
            config.MAX_BBOX_AREA_RATIO = 1.0  # Allow large detections
        else:
            config.MAX_BBOX_AREA_RATIO = float(config.MAX_BBOX_AREA_RATIO)

        # Require 3 consecutive frames for temporal consistency to reduce false positives
        if not hasattr(config, 'PERSISTENCE_REQUIRED'):
            config.PERSISTENCE_REQUIRED = 1  # TEMPORARY RESET for diagnostic
        else:
            config.PERSISTENCE_REQUIRED = int(config.PERSISTENCE_REQUIRED)

        # Raise detection confidence to reduce false positives from motion/skin
        if not hasattr(config, 'DETECTION_CONFIDENCE'):
            config.DETECTION_CONFIDENCE = 0.25  # TEMPORARY RESET for diagnostic
        else:
            config.DETECTION_CONFIDENCE = float(config.DETECTION_CONFIDENCE)

        # Performance monitoring
        self.perf_log_interval = 30  # Log performance every 30 frames
        self.inference_times = []
        self.processing_times = []
        self.last_perf_log = time.time()

        # Load fire model
        print(f"[Cam {self.camera_id}] Loading fire detection model.")
        self.fire_model = YOLO(config.MODEL_PATH)
        print(f"[Cam {self.camera_id}] Fire model loaded from {config.MODEL_PATH}")

        # For predict speed, prefer passing device on predict; don't rely on ambiguous defaults
        self.device = getattr(self.config, "DEVICE", "cpu")

        # set camera capture resolution to config values for faster capture
        self.cap = None
        self.cap_width = getattr(self.config, "CAP_WIDTH", 640)
        self.cap_height = getattr(self.config, "CAP_HEIGHT", 480)

        # build model name maps & primary indices for fire model
        fire_model_names = {i: n.lower() for i, n in getattr(self.fire_model, "names", {}).items()}

        # Primary classes for fire
        primary_flame_names = [n.lower() for n in config.PRIMARY_FLAME_CLASSES]

        self._fire_primary_class_indices = [i for i, n in fire_model_names.items() if n in primary_flame_names]

        print(f"[Cam {self.camera_id}] Fire model will use class indices: {self._fire_primary_class_indices}")

        self.running = False
        self.frame_count = 0
        self.daemon = True  # Allow program exit even if thread is running
        self.detect_enabled = True  # Flag to enable/disable detection

        # Continuous beep sound state
        self.beep_active = False
        self.beep_thread = None

        # CSV logging for flame detections
        self.csv_file = os.path.join(self.snapshot_dir, 'flame_detections.csv')
        self.csv_lock = threading.Lock()

    def _save_snapshot(self, frame):
        """Save JPEG snapshot and return filename (relative to app)."""
        name = f"{int(time.time())}_{uuid.uuid4().hex[:8]}.jpg"
        path = os.path.join(self.snapshot_dir, name)
        try:
            cv2.imwrite(path, frame)
            return name
        except Exception:
            return None

    def _write_snapshot_metadata(self, snapshot_name, detection_data):
        """Write a JSON sidecar next to a saved snapshot with detection metadata.

        The metadata will include: timestamp, camera_id, class, confidence (as 'accuracy'), bbox, and snapshot_file.
        Also appends detection results to CSV file.
        """
        try:
            if not snapshot_name:
                return False
            meta_name = os.path.splitext(snapshot_name)[0] + '.json'
            meta_path = os.path.join(self.snapshot_dir, meta_name)
            # Normalize detection_data and include an 'accuracy' field mirroring confidence
            meta = {
                'timestamp': detection_data.get('timestamp', time.time()),
                'camera_id': detection_data.get('camera_id', self.camera_id),
                'class': detection_data.get('class', ''),
                'confidence': float(detection_data.get('confidence', 0.0)),
                'accuracy': float(detection_data.get('confidence', 0.0)),
                'bbox': detection_data.get('bbox', []),
                'snapshot_file': snapshot_name
            }
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            # Append to CSV file with thread safety
            with self.csv_lock:
                file_exists = os.path.isfile(self.csv_file)
                with open(self.csv_file, 'a', newline='', encoding='utf-8') as csvfile:
                    fieldnames = ['timestamp', 'confidence', 'bbox', 'frame_id']
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow({
                        'timestamp': meta['timestamp'],
                        'confidence': meta['confidence'],
                        'bbox': str(meta['bbox']),  # Convert list to string for CSV
                        'frame_id': self.frame_count
                    })

            return True
        except Exception as e:
            print(f"[Cam {self.camera_id}] Failed to write metadata for {snapshot_name}: {e}")
            return False

    def _key_for_bbox(self, cls_name, bbox, frame_w, frame_h, grid=20):
        # coarse grid key to track same detection across frames
        x1,y1,x2,y2 = bbox
        cx = int(((x1+x2)/2) // max(1, frame_w/grid))
        cy = int(((y1+y2)/2) // max(1, frame_h/grid))
        return f"{cls_name.lower()}_{cx}_{cy}"

    def _valid_detection_for_alert(self, name, conf, bbox, frame_shape):
        # class-specific conf threshold
        class_thresholds = getattr(self.config, "CLASS_CONF_THRESHOLDS", {})
        threshold = class_thresholds.get(name, getattr(self.config, "ALERT_CONF_THRESHOLD", 0.45))
        if conf < threshold:
            return False

        h_img, w_img = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        area = w * h
        area_ratio = area / float(w_img * h_img)
        if area_ratio < getattr(self.config, "MIN_BBOX_AREA_RATIO", 0.003):
            return False

        # aspect ratio height/width
        aspect = h / float(w)
        # class-specific expected ranges - fallback to global ones
        ranges = getattr(self.config, "CLASS_ASPECT_RANGES", {}).get(name, (getattr(self.config, "MIN_ASPECT_RATIO", 0.8), getattr(self.config, "MAX_ASPECT_RATIO", 10.0)))
        if not (ranges[0] <= aspect <= ranges[1]):
            return False

        return True

    def _iou(self, a, b):
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        inter = w * h
        area_a = max(1, (a[2] - a[0])) * max(1, (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0])) * max(1, (b[3] - b[1]))
        union = area_a + area_b - inter
        return inter / float(union) if union > 0 else 0.0

    def _process_detections(self, fire_results, annotated_frame, scale=(1.0, 1.0)):
        """
        fire_results: ultralytics results from fire model
        annotated_frame: original BGR frame (streaming size)
        scale: (scale_x, scale_y) to convert xyxy from inference size -> original frame size
        """
        frame_h, frame_w = annotated_frame.shape[:2]
        sx, sy = scale

        # Build raw detections list for post-processing from both models
        raw_detections = []

        # Process fire model results
        for r in fire_results:
            boxes = getattr(r, "boxes", [])
            if boxes is not None:
                for box in boxes:
                    try:
                        # Handle different ultralytics versions - try different access methods
                        if hasattr(box, 'cls') and hasattr(box, 'conf') and hasattr(box, 'xyxy'):
                            # Newer ultralytics format
                            cls_tensor = box.cls
                            conf_tensor = box.conf
                            xyxy_tensor = box.xyxy

                            cls_id = int(cls_tensor.item()) if hasattr(cls_tensor, 'item') else int(cls_tensor)
                            conf = float(conf_tensor.item()) if hasattr(conf_tensor, 'item') else float(conf_tensor)
                            xy = xyxy_tensor.cpu().numpy().flatten().tolist() if hasattr(xyxy_tensor, 'cpu') else xyxy_tensor.tolist()
                        else:
                            # Fallback for older versions or different formats
                            cls_id = int(box.cls[0]) if hasattr(box.cls, '__getitem__') else int(box.cls)
                            conf = float(box.conf[0]) if hasattr(box.conf, '__getitem__') else float(box.conf)
                            xy = box.xyxy[0].tolist() if hasattr(box.xyxy, '__getitem__') else list(box.xyxy)
                    except Exception as e:
                        print(f"[Cam {self.camera_id}] Error accessing fire model box attributes: {e}")
                        continue

                    # scale to original frame coords
                    x1, y1, x2, y2 = xy
                    x1 = int(round(x1 * sx))
                    x2 = int(round(x2 * sx))
                    y1 = int(round(y1 * sy))
                    y2 = int(round(y2 * sy))
                    xy_scaled = [x1, y1, x2, y2]

                    cls_name = self.fire_model.names.get(cls_id, str(cls_id)).lower()

                    # 1) Basic confidence threshold (use detection confidence, not alert threshold)
                    if conf < getattr(self.config, "DETECTION_CONFIDENCE", 0.25):
                        print(f"[Cam {self.camera_id}] Fire detection rejected: low confidence {conf:.2f} for {cls_name}")
                        continue  # Skip detections below detection threshold

                    # 2) Decide if this is a primary flame (fire classes)
                    is_primary = cls_name in [c.lower() for c in self.config.PRIMARY_FLAME_CLASSES]

                    # Draw fire detections (red for flames)
                    color = (0, 0, 255) if is_primary else (0, 165, 255)  # Red for primary flames, orange for others
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated_frame, f"Fire: {cls_name} {conf:.2f}", (x1, max(20, y1-6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # Add to raw detections for post-processing
                    raw_detections.append({
                        'class': cls_name,
                        'conf': conf,
                        'bbox': xy_scaled,
                        'is_primary_flame': is_primary,
                        'model': 'fire'
                    })



        if getattr(self.config, "DEBUG_VERBOSE", False):
            logging.info(f"[Cam {self.camera_id}] raw_detections: {json.dumps(raw_detections)}")

        # Apply temporal persistence and stricter filters - COMMENTED OUT FOR DIAGNOSTIC
        # filtered = self.dpp.filter_and_count(raw_detections, annotated_frame)
        filtered = raw_detections  # DIRECT PASS-THROUGH FOR DIAGNOSTIC

        # DEBUG: Always print detection counts for troubleshooting
        print(f"[Cam {self.camera_id}] DEBUG: Raw detections: {len(raw_detections)}, Filtered: {len(filtered)}")

        if getattr(self.config, "DEBUG_VERBOSE", False):
            logging.info(f"[Cam {self.camera_id}] filtered_alerts: {json.dumps(filtered)}")

        # Control continuous beep sound based on detection type
        # Fire = critical alert, Smoke = soft alert, Both = highest priority
        has_fire = any(d.get('model') == 'fire' and d.get('is_primary_flame') for d in filtered)
        has_smoke = any(d.get('model') == 'smoke' and d.get('is_primary_flame') for d in filtered)

        if has_fire or has_smoke:  # Any detection - alert!
            if not self.beep_active:
                alert_type = "CRITICAL" if has_fire else "WARNING"
                if has_fire and has_smoke:
                    alert_type = "HIGHEST PRIORITY"
                print(f"[Cam {self.camera_id}] {alert_type} ALERT: Fire={has_fire}, Smoke={has_smoke}")
                self._start_beep()
        else:  # No detections
            if self.beep_active:
                self._stop_beep()

        # Only alert on filtered detections
        for d in filtered:
            cls_name = d['class']
            conf = d['conf']
            xy_scaled = d['bbox']

            # ---- NEW: optional target-class mode ----
            target = getattr(self.config, "TARGET_ALERT_CLASS", None)
            if target is not None and cls_name != target:
                continue
            # -----------------------------------------


            # debounce per track
            key = self._key_for_bbox(cls_name, xy_scaled, frame_w, frame_h)
            now = time.time()
            if now - self._last_alert_time.get(key, 0.0) < getattr(self.config, "ALERT_DEBOUNCE_SECONDS", 3.0):
                continue

            snapshot_file = self._save_snapshot(annotated_frame.copy())

            # a "primary flame" is only flame classes you define
            is_primary = cls_name in [c.lower() for c in self.config.PRIMARY_FLAME_CLASSES]

            detection_data = {
                "timestamp": now,
                "camera_id": self.camera_id,
                "class": cls_name,
                "confidence": conf,
                "bbox": xy_scaled,
                "is_primary_flame": is_primary,
                "snapshot_file": snapshot_file
            }
            try:
                print("[DEBUG] Enqueue", cls_name, conf, xy_scaled)
                # write metadata sidecar for saved snapshot (records accuracy/confidence)
                try:
                    self._write_snapshot_metadata(snapshot_file, detection_data)
                except Exception:
                    pass

                self.alert_queue.put_nowait(detection_data)
                self._last_alert_time[key] = now

                # immediate short buzzer on enqueue if enabled & confidence high
                if getattr(self.config, "BUZZER_ENABLED", True) and conf >= getattr(self.config, "BUZZER_CONF_THRESHOLD", 0.6):
                    print(f"[Cam {self.camera_id}] Single-beep triggered for {cls_name} {conf:.2f}")
                    def _single_beep():
                        try:
                            winsound.Beep(1000, 350)
                        except Exception:
                            pass
                    threading.Thread(target=_single_beep, daemon=True).start()

                if getattr(self.config, "DEBUG_VERBOSE", False):
                    logging.info(f"[Cam {self.camera_id}] enqueued_alert: {json.dumps(detection_data)}")
            except queue.Full:
                print(f"[Camera-{self.camera_id}] Alert queue full, dropping {cls_name} {conf:.2f}")

    def run(self):
        print(f"[Cam {self.camera_id}] Starting processor thread (Source: {self.camera_source})")
        self.running = True
        retry_delay = 5

        while self.running:
            try:
                # Camera opening
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.camera_source)
                    if not self.cap.isOpened():
                        self.cap = None
                        time.sleep(retry_delay)
                        continue
                    else:
                        # Set capture resolution for faster capture
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cap_width)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cap_height)
                        print(f"[Cam {self.camera_id}] Camera opened successfully at {self.cap_width}x{self.cap_height}.")

                ret, frame = self.cap.read()
                if not ret or frame is None:
                    print(f"[Cam {self.camera_id}] Warning: Failed to capture frame. Releasing and retrying...")
                    if self.cap: self.cap.release()
                    self.cap = None
                    time.sleep(retry_delay)
                    continue

                # Frame skipping to improve speed
                self.frame_count += 1
                if self.enable_frame_skipping and (self.frame_count % self.detect_every_n_frames != 0):
                    # still update frame for streaming but skip heavy inference
                    with self.frame_lock:
                        self.frame_dict[self.camera_id] = frame.copy()
                    time.sleep(0.001)
                    continue

                if self.detect_enabled:
                    # Prepare input frame for inference (resize if enabled)
                    orig_h, orig_w = frame.shape[:2]
                    input_frame = frame
                    input_h, input_w = orig_h, orig_w
                    if self.enable_resizing:
                        input_frame = cv2.resize(frame, (self.detect_w, self.detect_h))
                        input_h, input_w = input_frame.shape[:2]

                    # Compute scale to map inference boxes back to original frame
                    scale_x = orig_w / input_w
                    scale_y = orig_h / input_h

                    # Profile inference time
                    frame_start_time = time.time()

                    # Run fire model
                    inference_start_time = time.time()

                    # Fire model prediction
                    fire_predict_kwargs = {
                        "source": input_frame,
                        "conf": getattr(self.config, "DETECTION_CONFIDENCE", 0.35),
                        "imgsz": max(self.detect_w, self.detect_h),
                        "save": False,
                        "verbose": False,
                        "device": self.device,
                    }
                    if self._fire_primary_class_indices:
                        fire_predict_kwargs["classes"] = self._fire_primary_class_indices

                    fire_results = self.fire_model.predict(**fire_predict_kwargs)

                    inference_time = time.time() - inference_start_time

                    # CRITICAL DEBUG LINE - CHECK IF YOLO IS RUNNING
                    fire_boxes = sum(len(getattr(r, 'boxes', [])) for r in fire_results) if fire_results else 0
                    print(f"YOLO RESULTS: Fire={fire_boxes} boxes")
                    if fire_boxes > 0:
                        print("Detection in camera frame")

                    # DEBUG: Log inference results
                    print(f"[Cam {self.camera_id}] Inference completed: Fire={len(fire_results) if fire_results else 0} results ({fire_boxes} boxes)")

                    # Collect performance metrics
                    self.inference_times.append(inference_time)
                    if len(self.inference_times) > 10:  # Keep last 10 measurements
                        self.inference_times.pop(0)

                    # Enhanced performance logging
                    current_time = time.time()
                    if current_time - self.last_perf_log >= self.perf_log_interval:
                        avg_inference = sum(self.inference_times) / len(self.inference_times) if self.inference_times else 0
                        fps = 1.0 / avg_inference if avg_inference > 0 else 0
                        queue_size = self.alert_queue.qsize()
                        print(f"[Cam {self.camera_id}] Perf: Inf={avg_inference:.3f}s ({fps:.1f} FPS), Queue={queue_size}, Frames={self.frame_count}")
                        self.last_perf_log = current_time

                    # Start with clean frame for annotation
                    annotated_frame = frame.copy()

                    # Process detections for alerts and selective drawing (fire and smoke)
                    try:
                        self._process_detections(fire_results, annotated_frame, scale=(scale_x, scale_y))
                    except Exception as e:
                        print(f"[Camera-{self.camera_id}] Detection processing error: {e}")

                    # Update latest frame for streaming with flame annotations only
                    with self.frame_lock:
                        self.frame_dict[self.camera_id] = annotated_frame
                else:
                    # Detection disabled, just stream the raw frame
                    with self.frame_lock:
                        self.frame_dict[self.camera_id] = frame.copy()

                time.sleep(0.001)

            except Exception as e:
                print(f"[Cam {self.camera_id}] CRITICAL Error in processing loop: {e}")
                traceback.print_exc()
                if self.cap:
                    try: self.cap.release()
                    except: pass
                self.cap = None
                time.sleep(retry_delay * 2)

        if self.cap and self.cap.isOpened():
            try: self.cap.release()
            except Exception as e:
                print(f"[Cam {self.camera_id}] Error releasing camera on stop: {e}")
        print(f"[Cam {self.camera_id}] Processor thread stopped.")

    def _start_beep(self):
        """Start continuous beep sound when flames are detected."""
        if self.beep_active:
            return
        self.beep_active = True
        self.beep_thread = threading.Thread(target=self._beep_loop, daemon=True)
        self.beep_thread.start()
        print(f"[Cam {self.camera_id}] Beep sound started - flames detected!")

    def _stop_beep(self):
        """Stop continuous beep sound when no flames are detected."""
        if not self.beep_active:
            return
        self.beep_active = False
        if self.beep_thread and self.beep_thread.is_alive():
            self.beep_thread.join(timeout=1.0)
        print(f"[Cam {self.camera_id}] Beep sound stopped - no flames detected.")

    def _beep_loop(self):
        """Continuous beep loop using winsound."""
        try:
            while self.beep_active:
                winsound.Beep(1000, 500)  # 1000 Hz, 500ms beep
                time.sleep(0.1)  # Short pause between beeps for continuous effect
        except Exception as e:
            print(f"[Cam {self.camera_id}] Error in beep loop: {e}")

    def enable_detection(self):
        """Enable flame detection."""
        self.detect_enabled = True
        print(f"[Cam {self.camera_id}] Detection enabled.")

    def disable_detection(self):
        """Disable flame detection."""
        self.detect_enabled = False
        print(f"[Cam {self.camera_id}] Detection disabled.")

    def stop(self):
        """ Signals the thread to stop processing and releases camera. """
        print(f"[Cam {self.camera_id}] Stop signal received.")
        self.running = False
        # Stop beep sound
        if self.beep_active:
            self._stop_beep()
        if self.cap and self.cap.isOpened():
            try:
                self.cap.release()
            except Exception as e:
                print(f"[Cam {self.camera_id}] Error releasing camera on stop: {e}")
