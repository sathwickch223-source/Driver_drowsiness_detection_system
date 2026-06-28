# Driver Drowsiness Detection System

## Overview
The Driver Drowsiness Detection System is a computer vision project that detects signs of driver fatigue in real time using a webcam. It monitors the driver's eyes using facial landmark detection and calculates the Eye Aspect Ratio (EAR). If the driver's eyes remain closed for a specified duration, the system triggers an alarm to alert the driver and help prevent accidents.

## Features
- Real-time face detection
- Eye Aspect Ratio (EAR) based drowsiness detection
- Audio alarm for driver alert
- Webcam-based monitoring
- Lightweight and easy to run

## Technologies Used
- Python
- OpenCV
- dlib
- imutils
- SciPy
- NumPy
- Pygame

## Project Structure
```
Driver Drowsiness Detection System/
│── detection.py
│── music.wav
│── models/
│   └── shape_predictor_68_face_landmarks.dat
│── assests/
│   ├── eye1.jpg
│   ├── eye2.png
│   └── eye3.jpg
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/driver-drowsiness-detection.git
```

2. Install the required libraries:
```bash
pip install opencv-python dlib imutils scipy numpy pygame
```

3. Run the project:
```bash
python detection.py
```

## How It Works
1. Captures live video using the webcam.
2. Detects the driver's face and facial landmarks.
3. Calculates the Eye Aspect Ratio (EAR).
4. Monitors eye closure over consecutive frames.
5. Plays an alarm sound if drowsiness is detected.

## Applications
- Driver safety systems
- Smart transportation
- Fleet management
- Accident prevention

## Future Improvements
- Yawning detection
- Mobile notifications
- Head pose estimation
- Night vision support
- Deep learning-based fatigue detection

## Author
**Sathwick Chilukuri**

> **Note:** This project was developed for learning purposes to understand computer vision and real-time drowsiness detection using Python.
