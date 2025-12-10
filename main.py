import cv2
import mediapipe as mp
import pyautogui
import time
import math

PINCH_THRESHOLD = 0.3
RIGHT_CLICK_THRESHOLD = 0.35
MIDDLE_CURL_THRESHOLD = 0.3
CLICK_DELAY = 0.3
SCROLL_DELAY = 0.1
SMOOTHING_FACTOR = 0.5
TARGET_FPS = 30
FRAME_TIME = 1.0 / TARGET_FPS

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
pyautogui.FAILSAFE = False

screen_width, screen_height = pyautogui.size()

prev_x, prev_y = 0, 0
last_click_time = 0
click_count = 0
last_scroll_time = 0
scroll_direction = 0
prev_time = time.time()
frame_count = 0
fps = 0

while cap.isOpened():
    loop_start = time.time()
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb.flags.writeable = False

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            h, w, _ = frame.shape
            landmarks = hand_landmarks.landmark

            index_tip = landmarks[8]
            thumb_tip = landmarks[4]
            middle_tip = landmarks[12]
            index_mcp = landmarks[6]
            middle_pip = landmarks[10]
            wrist = landmarks[0]

            x = index_tip.x * screen_width
            y = index_tip.y * screen_height
            x = SMOOTHING_FACTOR * x + (1 - SMOOTHING_FACTOR) * prev_x
            y = SMOOTHING_FACTOR * y + (1 - SMOOTHING_FACTOR) * prev_y
            prev_x, prev_y = x, y
            try:
                pyautogui.moveTo(int(x), int(y))
            except pyautogui.PyAutoGUIException:
                print("Mouse movement failed")

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            current_time = time.time()

            hand_size = math.hypot(index_mcp.x - wrist.x, index_mcp.y - wrist.y)
            thumb_index_dist = math.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y) / hand_size
            index_middle_dist = math.hypot(index_tip.x - middle_tip.x, index_tip.y - middle_tip.y) / hand_size

            if thumb_index_dist < PINCH_THRESHOLD and current_time - last_click_time > CLICK_DELAY:
                if click_count == 1:
                    pyautogui.click()
                elif click_count == 2:
                    pyautogui.doubleClick()
                    click_count = 0
                click_count += 1
                last_click_time = current_time

            if index_middle_dist < RIGHT_CLICK_THRESHOLD and thumb_index_dist > PINCH_THRESHOLD and current_time - last_click_time > CLICK_DELAY:
                pyautogui.rightClick()
                last_click_time = current_time

            middle_curl = (middle_tip.y - middle_pip.y) > MIDDLE_CURL_THRESHOLD
            if middle_curl and current_time - last_scroll_time > SCROLL_DELAY:
                scroll_direction = -1 if index_tip.y < middle_tip.y else 1
                pyautogui.scroll(scroll_direction * 3)
                last_scroll_time = current_time

    frame_count += 1
    current_time = time.time()
    if current_time - prev_time >= 1.0:
        fps = frame_count / (current_time - prev_time)
        frame_count = 0
        prev_time = current_time
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Hand Mouse Control', frame)

    elapsed = time.time() - loop_start
    if elapsed < FRAME_TIME:
        time.sleep(FRAME_TIME - elapsed)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()