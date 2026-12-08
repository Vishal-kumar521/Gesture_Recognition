
"""Gesture Recognition - Six Gesture Notepad Controller"""

from pathlib import Path
import subprocess
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyautogui
import pygetwindow as gw


# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "gesture_mlp.joblib"

CAMERA_INDEX = 0
HOLD_TIME = 1.8
COOLDOWN = 2.0

FEATURE_COLUMNS = [f"feature_{i}" for i in range(63)]

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.15


# ---------------- LOAD MODEL ----------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print("MODEL LOADED")
print("Classes:", model.classes_)


# ---------------- MEDIAPIPE ----------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(hand_landmarks):
    points = []

    for landmark in hand_landmarks.landmark:
        points.append([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    points = np.array(points, dtype=np.float32)

    # Wrist ko origin banana
    points = points - points[0]

    # Scale normalization
    x_range = np.max(points[:, 0]) - np.min(points[:, 0])
    y_range = np.max(points[:, 1]) - np.min(points[:, 1])

    scale = max(x_range, y_range)

    if scale == 0:
        scale = 1.0

    points = points / scale

    return points.flatten()


# ---------------- NOTEPAD WINDOW ----------------

def get_notepad_window():
    try:
        windows = gw.getAllWindows()

        for window in windows:
            if "notepad" in window.title.lower():
                return window

    except Exception as error:
        print("WINDOW SEARCH ERROR:", error)

    return None


def focus_notepad():
    window = get_notepad_window()

    if window is None:
        return False

    try:
        if window.isMinimized:
            window.restore()

        window.activate()
        time.sleep(0.4)
        return True

    except Exception as error:
        print("FOCUS ERROR:", error)
        return False


# ---------------- SIX GESTURE ACTIONS ----------------

def open_notepad():
    try:
        # OPEN does not depend on old window detection.
        subprocess.Popen(["notepad.exe"], cwd=str(BASE_DIR))
        time.sleep(0.8)

        focus_notepad()

        return "OPEN REQUEST SENT: Notepad launch command executed"

    except Exception as error:
        return f"OPEN ERROR: {error}"


def close_notepad():
    if not focus_notepad():
        return "CLOSE FAILED: Notepad window not found"

    try:
        pyautogui.hotkey("alt", "f4")
        return "CLOSE COMMAND SENT"

    except Exception as error:
        return f"CLOSE ERROR: {error}"


def cut_text():
    if not focus_notepad():
        return "CUT FAILED: Notepad window not found"

    try:
        pyautogui.hotkey("ctrl", "x")
        return "CUT COMMAND SENT"

    except Exception as error:
        return f"CUT ERROR: {error}"


def paste_text():
    if not focus_notepad():
        return "PASTE FAILED: Notepad window not found"

    try:
        pyautogui.hotkey("ctrl", "v")
        return "PASTE COMMAND SENT"

    except Exception as error:
        return f"PASTE ERROR: {error}"


def maximize_notepad():
    if not focus_notepad():
        return "MAXIMIZE FAILED: Notepad window not found"

    try:
        window = get_notepad_window()
        if window:
            window.maximize()
            return "MAXIMIZE COMMAND SENT"

        return "MAXIMIZE FAILED: Window not found"

    except Exception as error:
        return f"MAXIMIZE ERROR: {error}"


def minimize_notepad():
    if not focus_notepad():
        return "MINIMIZE FAILED: Notepad window not found"

    try:
        window = get_notepad_window()
        if window:
            window.minimize()
            return "MINIMIZE COMMAND SENT"

        return "MINIMIZE FAILED: Window not found"

    except Exception as error:
        return f"MINIMIZE ERROR: {error}"


# ---------------- COMMAND MAPPING ----------------

COMMANDS = {
    "OPEN": open_notepad,
    "CLOSE": close_notepad,
    "CUT": cut_text,
    "PASTE": paste_text,
    "MAXIMIZE": maximize_notepad,
    "MINIMIZE": minimize_notepad
}


# ---------------- CAMERA ----------------

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("Camera could not be opened")


candidate_gesture = None
gesture_start_time = None
gesture_executed = False
last_command_time = 0

print("\nGESTURE CONTROL STARTED")
print("Press Q to quit")


try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Camera frame not received")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        current_gesture = None
        confidence = 0.0

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            features = extract_features(hand_landmarks)
            prediction = model.predict(
                np.array([features], dtype=np.float32)
            )[0]

            current_gesture = str(prediction).upper()

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(
                    np.array([features], dtype=np.float32)
                )[0]
                confidence = float(np.max(probabilities))

            cv2.putText(
                frame,
                f"Gesture: {current_gesture}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

        # Reset when hand is not detected
        if current_gesture is None:
            candidate_gesture = None
            gesture_start_time = None
            gesture_executed = False

        else:
            if current_gesture != candidate_gesture:
                candidate_gesture = current_gesture
                gesture_start_time = time.time()
                gesture_executed = False

            if (
                current_gesture in COMMANDS
                and not gesture_executed
                and gesture_start_time is not None
            ):
                held_time = time.time() - gesture_start_time

                if held_time >= HOLD_TIME:
                    if time.time() - last_command_time >= COOLDOWN:
                        print("\nExecuting:", current_gesture)

                        result_message = COMMANDS[current_gesture]()
                        print(result_message)

                        last_command_time = time.time()
                        gesture_executed = True

            if gesture_start_time is not None:
                held_time = time.time() - gesture_start_time
                cv2.putText(
                    frame,
                    f"Hold: {held_time:.1f}/{HOLD_TIME}s",
                    (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

        cv2.imshow("Gesture Recognition - Notepad Control", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()
    print("GESTURE CONTROL STOPPED")


