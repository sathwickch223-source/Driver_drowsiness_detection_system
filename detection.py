import os
import cv2
import dlib
import imutils
from imutils import face_utils
from scipy.spatial import distance
from pygame import mixer

# Initialize Pygame Mixer for Alert Sound
mixer.init()
sound_path = os.path.join(os.path.dirname(__file__), "music.wav")
mixer.music.load(sound_path)

def eye_aspect_ratio(eye):
    # Compute the euclidean distances between the two sets of vertical eye landmarks
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    # Compute the euclidean distance between the horizontal eye landmark
    C = distance.euclidean(eye[0], eye[3])
    # Compute the eye aspect ratio (EAR)
    ear = (A + B) / (2.0 * C)
    return ear

# Thresholds and parameters
EAR_THRESH = 0.25
FRAME_CHECK = 20

# Initialize dlib face detector and 68-landmark predictor
model_path = os.path.join(os.path.dirname(__file__), "models", "shape_predictor_68_face_landmarks.dat")
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor(model_path)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

cap = cv2.VideoCapture(0)
flag = 0

print("[INFO] Starting Driver Drowsiness Detection System...")
print("[INFO] Press 'q' or close the window to quit.")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("[WARNING] Failed to grab frame from webcam. Retrying...")
        cv2.waitKey(100)
        continue

    frame = imutils.resize(frame, width=600)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    subjects = detect(gray, 0)

    drowsy_detected = False

    for subject in subjects:
        shape = predict(gray, subject)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)

        # Draw eye outlines
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 255), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 255), 1)

        # Display EAR value on frame
        cv2.putText(frame, f"EAR: {ear:.2f}", (450, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if ear < EAR_THRESH:
            flag += 1
            if flag >= FRAME_CHECK:
                drowsy_detected = True
                # Visual Alerts on screen
                cv2.putText(frame, "**************** ALERT! DROWSINESS DETECTED! ****************", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv2.putText(frame, "STATUS: SLEEPING / DROWSY", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "**************** ALERT! DROWSINESS DETECTED! ****************", (10, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # Sound alert (play continuous loop without restarting every frame)
                if not mixer.music.get_busy():
                    mixer.music.play(-1)
        else:
            flag = 0
            cv2.putText(frame, "STATUS: EYES OPEN / AWAKE", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if mixer.music.get_busy():
                mixer.music.stop()

    if len(subjects) == 0:
        flag = 0
        if mixer.music.get_busy():
            mixer.music.stop()
        cv2.putText(frame, "STATUS: NO FACE DETECTED", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

    cv2.imshow("Driver Drowsiness Detection System", frame)

    # Check key press or window close
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    
    # Allow window close (X button) to break loop
    if cv2.getWindowProperty("Driver Drowsiness Detection System", cv2.WND_PROP_VISIBLE) < 1:
        break

# Cleanup
if mixer.music.get_busy():
    mixer.music.stop()
cv2.destroyAllWindows()
cap.release()
print("[INFO] Application closed successfully.")
 