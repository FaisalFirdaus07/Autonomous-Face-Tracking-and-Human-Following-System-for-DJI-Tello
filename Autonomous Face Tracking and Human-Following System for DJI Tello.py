import cv2
import numpy as np
from djitellopy import Tello
import time

# 1. Initialize and Connect to Drone
tello = Tello()
tello.connect()
print(f"Battery Life: {tello.get_battery()}%")

tello.streamon()
tello.takeoff()
# Move to eye level
tello.send_rc_control(0, 0, 20, 0)
time.sleep(2)

# 2. Parameters for Tracking
width, height = 360, 240
# Area range of the face rectangle to determine forward/backward movement
# If area < 6000, drone moves forward. If > 7000, it moves backward.
fb_range = [6000, 7000] 
pid = [0.4, 0.4, 0] # P, I, D gains for rotation
p_error = 0

# Load OpenCV's pre-trained Face Detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def find_face(img):
    """Detects faces and returns the center coordinates and area of the largest face."""
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(img_gray, 1.2, 8)
    
    face_list_center = []
    face_list_area = []

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cx = x + w // 2
        cy = y + h // 2
        area = w * h
        face_list_center.append([cx, cy])
        face_list_area.append(area)

    if len(face_list_area) != 0:
        # Track the largest face (the one closest to the drone)
        i = face_list_area.index(max(face_list_area))
        return img, [face_list_center[i], face_list_area[i]]
    else:
        return img, [[0, 0], 0]

def track_face(info, w, pid, p_error):
    """Calculates and sends RC commands to the drone based on face position."""
    area = info[1]
    x, y = info[0]
    fb = 0

    # PID Logic for Yaw (Rotation)
    error = x - w // 2
    speed = pid[0] * error + pid[1] * (error - p_error)
    speed = int(np.clip(speed, -100, 100))

    # Logic for Forward/Backward (Distance control)
    if area > fb_range[0] and area < fb_range[1]:
        fb = 0
    elif area > fb_range[1]:
        fb = -20 # Too close, move back
    elif area < fb_range[0] and area != 0:
        fb = 20  # Too far, move forward

    # If no face is detected, stay still
    if x == 0:
        speed = 0
        error = 0

    tello.send_rc_control(0, fb, 0, speed)
    return error

# 3. Main Loop
try:
    while True:
        # Get frame from Tello
        frame = tello.get_frame_read().frame
        img = cv2.resize(frame, (width, height))
        
        # Detection and Tracking
        img, info = find_face(img)
        p_error = track_face(info, width, pid, p_error)

        # Display Result
        cv2.imshow("Tello AI Face Follower", img)
        
        # Press 'q' to land safely
        if cv2.waitKey(1) & 0xFF == ord('q'):
            tello.land()
            break
finally:
    tello.land()
    cv2.destroyAllWindows()