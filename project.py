
# GESTURE CONTROLLED SCROLLING
# ---------- STEP 1: IMPORT LIBRARIES ----------
import cv2
import time
import pyautogui
import mediapipe as mp
import math

# ---------- STEP 2: MEDIAPIPE SETUP ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------- STEP 3: CONFIGURATIONS ----------
SCROLL_SPEED = 300
SCROLL_DELAY = 0.15

CAM_WIDTH = 640
CAM_HEIGHT = 480

last_scroll = 0
p_time = 0

# ---------- STEP 4: CALCULATE DISTANCE ----------
def calculate_distance(point1, point2):

    return math.sqrt(
        (point1.x - point2.x) ** 2 +
        (point1.y - point2.y) ** 2
    )

# ---------- STEP 5: DETECT GESTURE ----------
def detect_gesture(landmarks, handedness):

    fingers = []

    tips = [
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP
    ]

    # Check four fingers
    for tip in tips:

        if landmarks.landmark[tip].y < landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    # Check thumb
    thumb_tip = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]

    if handedness == "Right":
        thumb_extended = thumb_tip.x > thumb_ip.x
    else:
        thumb_extended = thumb_tip.x < thumb_ip.x

    fingers.append(1 if thumb_extended else 0)

    # Detect open palm and fist
    if sum(fingers) >= 5:
        gesture = "SCROLL UP"

    elif sum(fingers) == 0:
        gesture = "SCROLL DOWN"

    else:
        gesture = "NONE"

    # Calculate thumb-index distance
    index_tip = landmarks.landmark[
        mp_hands.HandLandmark.INDEX_FINGER_TIP
    ]

    thumb_index_distance = calculate_distance(
        thumb_tip,
        index_tip
    )

    return gesture, thumb_index_distance

# ---------- STEP 6: START WEBCAM ----------
cap = cv2.VideoCapture(0)

cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)

if not cap.isOpened():
    print("Error: Could not access webcam.")
    hands.close()
    raise SystemExit

print("GESTURE SCROLL CONTROL ACTIVE")
print("Open Palm: Scroll UP")
print("Closed Fist: Scroll DOWN")
print("Press Q to exit")

# ---------- STEP 7: MAIN LOOP ----------
while cap.isOpened():

    success, img = cap.read()

    if not success:
        break

    # Flip camera
    img = cv2.flip(img, 1)

    h, w, _ = img.shape

    # Convert to RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process hand
    results = hands.process(rgb)

    gesture = "NO HAND"
    handedness = "Unknown"
    scroll_speed = 0

    # ---------- STEP 8: HAND DETECTION ----------
    if results.multi_hand_landmarks:

        for hand, hand_info in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):

            handedness = hand_info.classification[0].label

            gesture, distance = detect_gesture(
                hand,
                handedness
            )

            # Draw hand landmarks
            mp_drawing.draw_landmarks(
                img,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # ---------- STEP 9: BOUNDING BOX ----------
            x_coordinates = [
                int(point.x * w)
                for point in hand.landmark
            ]

            y_coordinates = [
                int(point.y * h)
                for point in hand.landmark
            ]

            x1 = min(x_coordinates)
            y1 = min(y_coordinates)
            x2 = max(x_coordinates)
            y2 = max(y_coordinates)

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # ---------- STEP 10: SCROLL SPEED ----------
            # Thumb-index distance controls speed
            scroll_speed = int(
                SCROLL_SPEED * max(0.5, min(distance * 3, 2))
            )

            # ---------- STEP 11: SCROLL CONTROL ----------
            now = time.time()

            if now - last_scroll >= SCROLL_DELAY:

                if gesture == "SCROLL UP":

                    pyautogui.scroll(scroll_speed)

                    last_scroll = now

                elif gesture == "SCROLL DOWN":

                    pyautogui.scroll(-scroll_speed)

                    last_scroll = now

    # ---------- STEP 12: FPS ----------
    now = time.time()

    fps = 1 / (now - p_time) if p_time != 0 else 0

    p_time = now

    # ---------- STEP 13: DISPLAY FEEDBACK ----------
    cv2.putText(
        img,
        "Gesture: " + gesture,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        img,
        "Hand: " + handedness,
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    cv2.putText(
        img,
        "FPS: " + str(int(fps)),
        (10, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        img,
        "Scroll Speed: " + str(scroll_speed),
        (10, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ---------- STEP 14: SHOW CAMERA ----------
    cv2.imshow("Gesture Control Scrolling", img)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------- STEP 15: CLEANUP ----------
cap.release()

cv2.destroyAllWindows()

hands.close()

print("Gesture scrolling stopped.")
