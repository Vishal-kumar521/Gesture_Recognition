"""Gesture Recognition - safe computer control demo (Windows / Notepad).

Uses the trained six-gesture model at models/gesture_mlp.joblib.
Commands target only Notepad, so a wrong prediction will not close other apps.
"""

from pathlib import Path
import subprocess
import time
import ctypes

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyautogui
import pygetwindow as gw


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "gesture_mlp.joblib"
GESTURES = {"OPEN", "CLOSE", "CUT", "PASTE", "MAXIMIZE", "MINIMIZE"}
MIN_CONFIDENCE = 0.70
HOLD_SECONDS = 1.8
NO_HAND_RESET_SECONDS = 0.8
COOLDOWN_SECONDS = 2.0

pyautogui.FAILSAFE = True


def load_classifier():
    """Load an sklearn model, or a common model/scaler bundle."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model nahi mila: {MODEL_PATH}")
    saved = joblib.load(MODEL_PATH)
    scaler = None
    label_encoder = None
    if isinstance(saved, dict):
        model = next(
            (saved[key] for key in ("model", "classifier", "mlp", "clf", "pipeline")
             if key in saved),
            None,
        )
        scaler = saved.get("scaler")
        label_encoder = saved.get("label_encoder")
    else:
        model = saved
    if model is None or not hasattr(model, "predict"):
        raise ValueError(
            "Model ka format alag hai. live_predict.py ka code bhejo, "
            "taaki isi model ke hisaab se adapt kar sakein."
        )
    return model, scaler, label_encoder


def extract_features(hand_landmarks):
    """Exactly the same 63 wrist-relative features as collect_data.py."""
    points = hand_landmarks.landmark
    wrist = points[0]
    scale = max(
        max(p.x for p in points) - min(p.x for p in points),
        max(p.y for p in points) - min(p.y for p in points),
        0.001,
    )
    features = []
    for point in points:
        features.extend([
            (point.x - wrist.x) / scale,
            (point.y - wrist.y) / scale,
            (point.z - wrist.z) / scale,
        ])
    return np.asarray(features, dtype=np.float32).reshape(1, -1)


def predict_gesture(model, scaler, encoder, features):
    if scaler is not None:
        features = scaler.transform(features)
    raw_label = model.predict(features)[0]
    if encoder is not None:
        try:
            raw_label = encoder.inverse_transform([raw_label])[0]
        except (ValueError, TypeError):
            pass
    label = str(raw_label).upper().strip()
    confidence = 1.0
    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(features)[0]))
    return label, confidence


def get_notepad_window():
    """Return a real Notepad top-level window, not any similarly named app."""
    for win in gw.getWindowsWithTitle("Notepad"):
        title = win.title.strip().lower()
        if win.isVisible and (title == "notepad" or title.endswith(" - notepad")):
            return win
    return None


def focus_window(win):
    """Bring Notepad to the front before sending keyboard shortcuts."""
    try:
        if win.isMinimized:
            win.restore()
        win.activate()
    except Exception:
        # Windows sometimes refuses PyGetWindow.activate despite a valid HWND.
        ctypes.windll.user32.SetForegroundWindow(win._hWnd)
    time.sleep(0.30)
    return ctypes.windll.user32.GetForegroundWindow() == win._hWnd


def run_command(label):
    """Apply commands only to Notepad for a safer first demo."""
    try:
        if label == "OPEN":
            win = get_notepad_window()
            if win is None:
                subprocess.Popen(["notepad.exe"])
                return "OPEN: Notepad launched"
            if focus_window(win):
                return "OPEN: Notepad already open"
            return "OPEN: Cannot focus Notepad"

        win = get_notepad_window()
        if win is None:
            return "First show OPEN to launch Notepad"

        if label == "MAXIMIZE":
            win.maximize()
            return "MAXIMIZE: Notepad maximized"

        if label == "MINIMIZE":
            win.minimize()
            return "MINIMIZE: Notepad minimized"

        if label == "CLOSE":
            # Notepad asks whether to save, if it contains unsaved changes.
            win.close()
            return "CLOSE: Notepad close requested"

        if label in ("CUT", "PASTE"):
            if not focus_window(win):
                return "Notepad focus failed; no key sent"
            if label == "CUT":
                pyautogui.hotkey("ctrl", "x")
                return "CUT: Selected Notepad text cut"
            pyautogui.hotkey("ctrl", "v")
            return "PASTE: Clipboard pasted in Notepad"
    except Exception as exc:
        return f"Command error: {type(exc).__name__}: {exc}"
    return "Unknown gesture"


def main():
    model, scaler, encoder = load_classifier()
    hands_module = mp.solutions.hands
    hands = hands_module.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    draw = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        hands.close()
        print("Camera open nahi ho raha. Pehle live_predict.py band karo.")
        return

    armed = False
    ready = True
    candidate = None
    candidate_since = 0.0
    no_hand_since = None
    last_action = -1000.0
    message = "Press A to enable commands"

    print("\nGESTURE CONTROL STARTED (NOTEPAD DEMO)")
    print("A = Commands ON/OFF (camera window active hone par)")
    print("Q = Quit")
    print("Hold a gesture for 1.8 sec; then remove your hand for 1 sec.")
    print("Actions affect Notepad only, not VS Code or other apps.\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame nahi mil raha.")
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            now = time.monotonic()
            label, confidence = None, 0.0

            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                draw.draw_landmarks(frame, hand, hands_module.HAND_CONNECTIONS)
                features = extract_features(hand)
                label, confidence = predict_gesture(model, scaler, encoder, features)
                if label not in GESTURES or confidence < MIN_CONFIDENCE:
                    label = None

            if label is None:
                candidate = None
                if no_hand_since is None:
                    no_hand_since = now
                if now - no_hand_since >= NO_HAND_RESET_SECONDS:
                    ready = True
            else:
                no_hand_since = None
                if candidate != label:
                    candidate = label
                    candidate_since = now
                stable_for = now - candidate_since
                if (armed and ready and stable_for >= HOLD_SECONDS
                        and now - last_action >= COOLDOWN_SECONDS):
                    message = run_command(label)
                    print(message)
                    last_action = time.monotonic()
                    ready = False

            # Overlay instructions and feedback on webcam preview.
            h, w = frame.shape[:2]
            def line(text, y, color=(255, 255, 255), size=0.6):
                cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                            size, color, 2, cv2.LINE_AA)

            line("A = ARM / PAUSE    Q = QUIT", 30, (0, 255, 255))
            line("COMMANDS: " + ("ON" if armed else "PAUSED"), 62,
                 (0, 220, 0) if armed else (0, 165, 255))
            line("GESTURE: " + (label or "No confident gesture") +
                 (f" ({confidence:.0%})" if label else ""), 95)
            if label and ready:
                line(f"HOLD: {min(now - candidate_since, HOLD_SECONDS):.1f}/{HOLD_SECONDS:.1f}s", 127)
            elif not ready:
                line("Remove hand for 1 sec to reset", 127, (0, 255, 255), 0.5)
            line(message[:55], max(160, h - 20), (255, 255, 0), 0.48)
            cv2.imshow("Gesture Control - Notepad Demo", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("a"):
                armed = not armed
                candidate = None
                ready = False  # Require a hand-out reset after arming.
                no_hand_since = None
                message = "Commands ON: remove hand, then show a gesture" if armed else "Commands PAUSED"
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
    print("Gesture Control stopped.")


if __name__ == "__main__":
    main()
