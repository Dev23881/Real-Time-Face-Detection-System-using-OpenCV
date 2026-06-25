import cv2
import time

# =====================================================
# REAL-TIME FACE DETECTION SYSTEM
# Author : Dev Setia
# Technology : OpenCV
# Description :
# Detects human faces in real time using Haar Cascade
# and displays face count and FPS.
# =====================================================

# Load Haar Cascade Classifier
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Initialize Webcam
camera = cv2.VideoCapture(0)

# Check Camera
if not camera.isOpened():
    print("Error: Unable to access webcam.")
    exit()

previous_time = 0

while True:

    success, frame = camera.read()

    if not success:
        print("Error: Failed to capture frame.")
        break

    # Mirror Effect
    frame = cv2.flip(frame, 1)

    # Convert to Grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Face Detection
    faces = face_detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    # Draw Bounding Boxes
    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # FPS Calculation
    current_time = time.time()

    fps = 0
    if previous_time != 0:
        fps = 1 / (current_time - previous_time)

    previous_time = current_time

    # Dashboard Panel
    cv2.rectangle(frame, (10, 10), (370, 130), (40, 40, 40), -1)

    cv2.putText(
        frame,
        "REAL-TIME FACE DETECTION SYSTEM",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Faces Detected : {len(faces)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    # Display Window
    cv2.imshow("Face Detection System", frame)

    # ESC Key to Exit
    key = cv2.waitKey(1)

    if key == 27:
        break

# Release Resources
camera.release()
cv2.destroyAllWindows()