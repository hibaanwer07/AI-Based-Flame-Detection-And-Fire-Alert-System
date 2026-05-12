from django.shortcuts import render
from django.http import JsonResponse, StreamingHttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST
import cv2
import time
import threading
import queue
from .yolo.camera_preprocessing import CameraProcessor
import os
from PIL import Image as PILImage
import pandas as pd
import base64
import io
import numpy as np
from ultralytics import YOLO
import json
from datetime import datetime

# Configuration class for the app
class Config:
    def __init__(self):
        self.MODEL_PATH = '../../runs/train/yolov8-fire-new/weights/best.pt'  # Path to trained fire model
        self.PRIMARY_FLAME_CLASSES = ['continuous_fire - v6 original_raw-images']  # Fire classes

        self.DEVICE = 'cpu'  # or 'cuda' if GPU available
        self.MODEL_INPUT_SIZE = 640
        self.CAP_WIDTH = 640
        self.CAP_HEIGHT = 480
        self.DETECT_EVERY_N_FRAMES = 5
        self.DETECTION_CONFIDENCE = 0.4  # Lowered to improve detection sensitivity
        self.ALERT_CONF_THRESHOLD = 0.5  # Lowered to match detection confidence
        self.MIN_FLAME_CONFIDENCE = 0.4  # Match detection confidence for consistency
        self.MIN_BBOX_AREA_RATIO = 0.0005  # Even smaller minimum area for tiny flames
        self.MAX_BBOX_AREA_RATIO = 0.9  # Allow larger detections
        self.MIN_ELONGATION_RATIO = 0.3  # Allow more varied flame shapes
        self.PERSISTENCE_REQUIRED = 2  # Require fewer consecutive frames to confirm fire
        self.ALERT_DEBOUNCE_SECONDS = 5.0
        self.BUZZER_ENABLED = True
        self.BUZZER_CONF_THRESHOLD = 0.6
        self.SNAPSHOT_DIR = 'snapshots'
        self.DEBUG_VERBOSE = True

# Global variables for camera processor
camera_processor = None
alert_queue = queue.Queue(maxsize=100)
frame_dict = {}
frame_lock = threading.Lock()
alerts = []

def start_detection(camera_source=0):
    global camera_processor
    if camera_processor is None:
        config = Config()
        os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
        camera_processor = CameraProcessor(
            camera_id=1,
            camera_source=camera_source,
            config=config,
            alert_queue=alert_queue,
            frame_dict=frame_dict,
            frame_lock=frame_lock
        )
        camera_processor.start()
        return True
    return False

def stop_detection():
    global camera_processor
    if camera_processor is not None:
        camera_processor.stop()
        camera_processor.join()
        camera_processor = None
        return True
    return False

def generate_frames():
    while True:
        with frame_lock:
            if 1 in frame_dict:
                frame = frame_dict[1].copy()
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Encode as JPEG
                ret, buffer = cv2.imencode('.jpg', cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.1)

def index(request):
    return render(request, 'index.html')

def camera_feed(request):
    return StreamingHttpResponse(generate_frames(),
                                content_type='multipart/x-mixed-replace; boundary=frame')

def start_detection_view(request):
    camera_source = request.GET.get('camera', '0')
    if camera_source.startswith('file:'):
        # Handle file input for testing without camera
        return JsonResponse({'status': 'file_mode', 'message': 'File mode selected - upload images to test detection'})
    else:
        camera_source = int(camera_source)
        if start_detection(camera_source):
            return JsonResponse({'status': 'started'})
        else:
            return JsonResponse({'status': 'already_running'})

def stop_detection_view(request):
    if stop_detection():
        return JsonResponse({'status': 'stopped'})
    else:
        return JsonResponse({'status': 'not_running'})

def enable_detection_view(request):
    global camera_processor
    if camera_processor is not None:
        camera_processor.enable_detection()
        return JsonResponse({'status': 'enabled'})
    else:
        return JsonResponse({'status': 'no_processor'})

def disable_detection_view(request):
    global camera_processor
    if camera_processor is not None:
        camera_processor.disable_detection()
        return JsonResponse({'status': 'disabled'})
    else:
        return JsonResponse({'status': 'no_processor'})

def get_alerts_view(request):
    global alerts
    # Get new alerts from queue
    new_alerts = []
    while not alert_queue.empty():
        try:
            alert = alert_queue.get_nowait()
            alerts.append(alert)
            new_alerts.append(alert)
        except queue.Empty:
            break

    # Return last 10 alerts
    recent_alerts = alerts[-10:]
    for alert in recent_alerts:
        # Only format numeric timestamps; avoid re-formatting strings (prevents TypeError on repeated calls)
        ts = alert.get('timestamp')
        if isinstance(ts, (int, float)):
            alert['timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))

    return JsonResponse(recent_alerts, safe=False)

def get_latest_snapshot_view(request):
    global alerts
    if alerts:
        latest_alert = alerts[-1]
        if latest_alert.get('snapshot_file'):
            snapshot_path = os.path.join('snapshots', latest_alert['snapshot_file'])
            if os.path.exists(snapshot_path):
                with open(snapshot_path, 'rb') as f:
                    img_data = f.read()
                img_base64 = base64.b64encode(img_data).decode('utf-8')
                return JsonResponse({
                    'image': f'data:image/jpeg;base64,{img_base64}',
                    'class': latest_alert['class'],
                    'confidence': latest_alert['confidence']
                })
    return JsonResponse({})

def download_pdf_view(request):
    from .generate_pdf_report import generate_pdf_report
    import os
    from django.http import HttpResponse

    # Generate PDF using the existing script
    output_file = 'fire_detection_report.pdf'
    success = generate_pdf_report(snapshot_dir='snapshots', output_file=output_file)

    if success and os.path.exists(output_file):
        with open(output_file, 'rb') as f:
            response = HttpResponse(f.read(), content_type='application/pdf')
            response['Content-Disposition'] = f'attachment; filename="{output_file}"'
            return response
    else:
        return JsonResponse({'error': 'Failed to generate PDF report'})

@csrf_exempt
@require_POST
def upload_image_view(request):
    try:
        if 'file' not in request.FILES:
            return JsonResponse({'error': 'No file part'})

        file = request.FILES['file']
        if file.name == '':
            return JsonResponse({'error': 'No selected file'})

        if file and file.name.lower().endswith(('.png', '.jpg', '.jpeg')):
            # Read image and ensure RGB (drop alpha if present)
            image = PILImage.open(file).convert('RGB')
            image_array = np.array(image)
            # Convert RGB to BGR for YOLO (models trained on OpenCV BGR format)
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

            # Load YOLO model
            config = Config()
            yolo_model = YOLO(config.MODEL_PATH)

            # Run detection with debug info
            print(f"Running detection with conf={config.DETECTION_CONFIDENCE}")
            results = yolo_model.predict(image_array, conf=config.DETECTION_CONFIDENCE, verbose=True)
            print(f"Results type: {type(results)}, length: {len(results) if results else 0}")

            # Process results using correct logic
            detections = []
            fire_detected = False

            print(f"DEBUG: Number of results: {len(results) if results else 0}")
            if results and len(results) > 0:
                result = results[0]
                print(f"DEBUG: Result type: {type(result)}")

                # Debug: print model class mapping if verbose
                try:
                    if config.DEBUG_VERBOSE:
                        print('Model class names:', result.names)
                except Exception:
                    pass

                print(f"DEBUG: Result has boxes: {hasattr(result, 'boxes')}")
                if hasattr(result, 'boxes') and result.boxes is not None:
                    print(f"TOTAL BOXES: {len(result.boxes)}")

                    # Check ALL boxes for fire detection
                    for box in result.boxes:
                        # Extract confidence correctly
                        try:
                            conf = float(box.conf[0]) if hasattr(box.conf, '__getitem__') else float(box.conf)
                        except Exception:
                            conf = float(getattr(box, 'confidence', 0.0))

                        print(f"CONF: {conf:.4f}")

                        # Check if this box meets the fire detection criteria
                        if conf >= config.DETECTION_CONFIDENCE:
                            fire_detected = True

                            # Extract class id and name
                            try:
                                class_id = int(box.cls[0]) if hasattr(box.cls, '__getitem__') else int(box.cls)
                            except Exception:
                                class_id = int(getattr(box, 'class', 0))

                            class_name = result.names[class_id] if hasattr(result, 'names') and class_id in result.names else str(class_id)

                            # Extract bbox
                            try:
                                bbox = box.xyxy[0].tolist() if hasattr(box.xyxy, '__getitem__') else list(map(float, box.xyxy))
                            except Exception:
                                bbox = [0, 0, 0, 0]

                            detections.append({
                                'class': class_name,
                                'confidence': conf,
                                'bbox': bbox
                            })

            print(f"Fire detected: {fire_detected}, Total valid detections: {len(detections)}")

            # Annotate image (draw boxes if any)
            annotated_image = image_array.copy()
            if detections:
                for detection in detections:
                    bbox = detection['bbox']
                    x1, y1, x2, y2 = map(int, bbox)
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{detection['class']} {detection['confidence']:.2f}"
                    cv2.putText(annotated_image, label, (x1, max(15, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Convert to base64 and return results (detections may be empty)
            success, encoded_img = cv2.imencode('.jpg', cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
            if success:
                img_base64 = base64.b64encode(encoded_img.tobytes()).decode('utf-8')
                return JsonResponse({
                    'image': f'data:image/jpeg;base64,{img_base64}',
                    'detections': detections
                })
            else:
                return JsonResponse({'error': 'Failed to encode image'})

        return JsonResponse({'error': 'Invalid file type'})

    except Exception as e:
        print(f"Error in upload_image: {e}")
        return JsonResponse({'error': str(e)})
