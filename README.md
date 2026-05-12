# AI-Based Flame Detection And Fire Alert System

## Overview

The AI-Based Flame Detection And Fire Alert System is a real-time fire monitoring application developed using Flask, OpenCV, and AI-powered object detection techniques. The system detects flames from live camera feeds and instantly triggers alerts to improve safety and emergency response.

The application provides live video streaming, flame detection annotations, automatic snapshot capturing, and a responsive dashboard for real-time monitoring.

---

## Features

- Real-Time Flame Detection using AI models
- Live Camera Streaming with Detection Annotations
- Instant Fire Alert Notifications
- Automatic Snapshot Capture
- Responsive Flask Dashboard
- Multiple Camera Support (Webcam / RTSP)
- Detection History Storage using SQLite
- AI-Powered Monitoring System

---

## Project Structure

```plaintext
AI-Based-Flame-Detection-And-Fire-Alert-System/
│
├── static/                    # Static files
│   ├── snapshots/             # Saved flame snapshots
│   ├── css/                   # Stylesheets
│   ├── js/                    # JavaScript files
│   └── images/                # Images and icons
│
├── templates/                 # HTML templates
│   ├── index.html             # Main dashboard
│   ├── alerts.html            # Alerts page
│   ├── login.html             # Login page
│   └── register.html          # Register page
│
├── models/                    # AI model files
├── instance/                  # SQLite database
├── app.py                     # Main Flask application
├── detect.py                  # Flame detection logic
├── camera.py                  # Camera processing
├── database.py                # Database configuration
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## Technologies Used

- Python
- Flask
- OpenCV
- YOLO / Deep Learning
- SQLite
- HTML
- CSS
- JavaScript
- Bootstrap

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/hibaanwer07/AI-Based-Flame-Detection-And-Fire-Alert-System.git

cd AI-Based-Flame-Detection-And-Fire-Alert-System
```

---

### Create Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Flask server:

```bash
python app.py
```

Open your browser and visit:

```plaintext
http://127.0.0.1:5000
```

---

## Configuration

### Camera Source

Configure webcam index or RTSP URL inside the camera configuration file.

### Detection Settings

Modify confidence threshold and detection parameters in the detection script.

### Snapshot Storage

Captured flame snapshots are stored inside:

```plaintext
static/snapshots/
```

---

## How It Works

1. Captures video feed using OpenCV
2. Processes frames using AI detection model
3. Detects flames in real time
4. Draws detection bounding boxes
5. Generates alerts and saves snapshots
6. Displays results on Flask dashboard

---

## Future Improvements

- Email Alert System
- SMS Notifications
- MQTT Integration
- Cloud Database Support
- Smoke Detection
- Mobile App Integration
- Analytics Dashboard

---

## Contributing

1. Fork the repository
2. Create a new branch

```bash
git checkout -b feature-name
```

3. Commit changes

```bash
git commit -m "Added new feature"
```

4. Push changes

```bash
git push origin feature-name
```

5. Open a Pull Request

---

## License

This project is licensed under the MIT License.

---

## Acknowledgments

- Flask
- OpenCV
- YOLO
- Python

---

## Author

### Hiba Anwer

AI & Machine Learning Developer  
Focused on Computer Vision and Intelligent Monitoring Systems.
