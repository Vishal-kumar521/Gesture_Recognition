
import cv2
import mediapipe as mp
import csv
import time
import os

# -----------------------------
# SETTINGS
# -----------------------------

DATA_FILE = "data/gesture_data.csv"

GESTURES = {
    ord("1"): "OPEN",
    ord("2"): "CLOSE",
    ord("3"): "CUT",
    ord("4"): "PASTE",
    ord("5"): "MAXIMIZE",
    ord("6"): "MINIMIZE"
}

SAMPLES_PER_GESTURE = 80

# -----------------------------
# CREATE DATA FOLDER
# -----------------------------

os.makedirs("data", exist_ok=True)

# -----------------------------
# INITIALIZE MEDIAPIPE
# -----------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# OPEN DATASET FILE
# -----------------------------

file_exists = (
    os.path.exists(DATA_FILE)
    and os.path.getsize(DATA_FILE) > 0
)

csv_file = open(DATA_FILE, "a", newline="")
writer = csv.writer(csv_file)

if not file_exists:
    header = [f"feature_{i}" for i in range(63)]
    header.append("label")
    writer.writerow(header)
    csv_file.flush()

# -----------------------------
# START CAMERA
# -----------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open nahi ho raha!")
    csv_file.close()
    hands.close()
    raise SystemExit

current_gesture = None
sample_count = 0
capture_start = None
last_capture_time = 0

print("\nGESTURE DATA COLLECTION STARTED")
print("1 = OPEN")
print("2 = CLOSE")
print("3 = CUT")
print("4 = PASTE")
print("5 = MAXIMIZE")
print("6 = MINIMIZE")
print("Press Q to quit\n")

# -----------------------------
# MAIN LOOP
# -----------------------------

while True:

    success, frame = cap.read()

    if not success:
        print("Camera frame error!")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)
    landmarks = None

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        points = hand.landmark
        wrist = points[0]

        xs = [p.x for p in points]
        ys = [p.y for p in points]

        scale = max(
            max(xs) - min(xs),
            max(ys) - min(ys),
            0.001
        )

        landmarks = []

        for point in points:
            landmarks.extend([
                (point.x - wrist.x) / scale,
                (point.y - wrist.y) / scale,
                (point.z - wrist.z) / scale
            ])

    # -----------------------------
    # SHOW ALL 6 GESTURES
    # -----------------------------

    cv2.putText(
        frame,
        "1=OPEN  2=CLOSE  3=CUT",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "4=PASTE  5=MAXIMIZE  6=MINIMIZE",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Q = QUIT",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # -----------------------------
    # COLLECT SAMPLES
    # -----------------------------

    if current_gesture is not None:

        now = time.monotonic()

        if now - capture_start < 3:

            remaining = max(
                1, 3 - int(now - capture_start)
            )

            cv2.putText(
                frame,
                f"GET READY: {remaining}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )

        else:

            if (
                landmarks is not None
                and sample_count < SAMPLES_PER_GESTURE
                and now - last_capture_time >= 0.15
            ):

                row = landmarks + [current_gesture]
                writer.writerow(row)
                csv_file.flush()

                sample_count += 1
                last_capture_time = now

            cv2.putText(
                frame,
                f"GESTURE: {current_gesture}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"SAMPLES: {sample_count}/{SAMPLES_PER_GESTURE}",
                (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            if sample_count >= SAMPLES_PER_GESTURE:

                print(
                    f"{current_gesture} DATA COMPLETED!"
                )

                current_gesture = None

                print("Select next gesture.")

    else:

        cv2.putText(
            frame,
            "SELECT GESTURE: 1 / 2 / 3 / 4 / 5 / 6",
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Gesture Dataset Collection",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if (
        key in GESTURES
        and current_gesture is None
    ):

        current_gesture = GESTURES[key]

        sample_count = 0
        capture_start = time.monotonic()
        last_capture_time = 0

        print(
            f"Collecting {current_gesture}..."
        )

# -----------------------------
# CLEANUP
# -----------------------------

cap.release()
hands.close()
csv_file.close()

cv2.destroyAllWindows()

print("Dataset saved successfully!")
print("Location:", DATA_FILE)
