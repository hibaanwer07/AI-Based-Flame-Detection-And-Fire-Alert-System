from ultralytics import YOLO
import cv2
import os

# Load the trained model
model_path = '../../../runs/train/yolov8-fire-new/weights/best.pt'
print(f"Loading model from: {model_path}")
print(f"Model file exists: {os.path.exists(model_path)}")

if not os.path.exists(model_path):
    print("Model file not found. Checking alternative locations...")
    # Try alternative paths
    alt_paths = [
        '../../../runs/train/yolov8-fire-new/weights/best.pt',
        '../../../runs/train/yolov8-fire/weights/best.pt',
        '../../../runs/train/yolov8-fire2/weights/best.pt'
    ]
    for alt_path in alt_paths:
        if os.path.exists(alt_path):
            model_path = alt_path
            print(f"Found model at: {model_path}")
            break
    else:
        print("No model file found in any expected location!")
        exit(1)

model = YOLO(model_path)  # path to your trained model

def run_detection(image_path=None, image_array=None, conf=0.001):
    """Run detection on image path or array"""
    if image_path:
        print(f"Testing with image: {image_path}")
        print(f"Image file exists: {os.path.exists(image_path)}")

        if not os.path.exists(image_path):
            print("Test image not found. Checking alternative locations...")
            # Try alternative paths
            alt_image_paths = [
                '../../../fire vision.v1i.yolov8/test/images/CarInFlames-FireFighterHelmetCam5100_png_jpg.rf.a46212adf24a4c45942f33dc28cb82d3.jpg',
                '../../../fire vision.v1i.yolov8/test/images/-_png_jpg.rf.ed13d9e3cc1ea82f7174b05402683dbd.jpg'
            ]
            for alt_image_path in alt_image_paths:
                if os.path.exists(alt_image_path):
                    image_path = alt_image_path
                    print(f"Found test image at: {test_image_path}")
                    break
            else:
                print("No test image found in any expected location!")
                return None

        # Perform inference on an image
        results = model(image_path, conf=conf, verbose=True)
    elif image_array is not None:
        # Perform inference on image array
        results = model(image_array, conf=conf, verbose=True)
    else:
        return None

    # Process results
    detections = []
    print(f"\nNumber of results: {len(results)}")
    for i, result in enumerate(results):
        print(f"\nResult {i}: {type(result)}")

        # Check for boxes
        if hasattr(result, 'boxes') and result.boxes is not None:
            print(f"Number of boxes: {len(result.boxes)}")
            if len(result.boxes) > 0:
                for j, box in enumerate(result.boxes):
                    print(f"Box {j}: {box}")
                    # Extract confidence if available
                    if hasattr(box, 'conf'):
                        conf_val = float(box.conf[0]) if hasattr(box.conf, '__getitem__') else float(box.conf)
                        print(f"  Confidence: {conf_val}")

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
                            'confidence': conf_val,
                            'bbox': bbox
                        })
            else:
                print("No boxes detected")
        else:
            print("No boxes attribute found")

        # Check for other attributes
        if hasattr(result, 'names') and result.names:
            print(f"Class names: {result.names}")

    return results, detections
