
import cv2
import mediapipe as mp
import joblib
import os
import pandas as pd
from collections import deque, Counter

# --------------------------------
# LOAD TRAINED MLP MODEL
# --------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "gesture_mlp.joblib"
)

print("Loading trained MLP model...")

if not os.path.exists(MODEL_PATH):
    print("ERROR: Trained model not found!")
    raise SystemExit

model = joblib.load(MODEL_PATH)

print("MLP Model Loaded Successfully!")

print("Available Gestures:")
print(model.classes_)

# --------------------------------
# INITIALIZE MEDIAPIPE
# --------------------------------

mp_hands = mp.solutions.hands

mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --------------------------------
# START WEBCAM
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera not opening!")
    hands.close()
    raise SystemExit

print("\nCamera Started!")
print("Show your hand to the camera.")
print("Press Q to exit.")

# --------------------------------
# PREDICTION SETTINGS
# --------------------------------

feature_names = [
    f"feature_{i}"
    for i in range(63)
]

prediction_history = deque(maxlen=7)

CONFIDENCE_THRESHOLD = 0.65

# --------------------------------
# MAIN CAMERA LOOP
# --------------------------------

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

    gesture_name = "NO HAND"

    confidence = 0.0

    # --------------------------------
    # DETECT HAND
    # --------------------------------

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        # --------------------------------
        # EXTRACT SAME 63 FEATURES
        # --------------------------------

        points = hand.landmark

        wrist = points[0]

        xs = [p.x for p in points]
        ys = [p.y for p in points]

        scale = max(
            max(xs) - min(xs),
            max(ys) - min(ys),
            0.001
        )

        features = []

        for point in points:

            features.extend([
                (point.x - wrist.x) / scale,
                (point.y - wrist.y) / scale,
                (point.z - wrist.z) / scale
            ])

        # --------------------------------
        # MLP MODEL PREDICTION
        # --------------------------------

        input_data = pd.DataFrame(
            [features],
            columns=feature_names
        )

        probabilities = model.predict_proba(
            input_data
        )[0]

        best_index = probabilities.argmax()

        prediction = model.classes_[
            best_index
        ]

        confidence = float(
            probabilities[best_index]
        )

        # --------------------------------
        # CONFIDENCE CHECK
        # --------------------------------

        if confidence >= CONFIDENCE_THRESHOLD:

            prediction_history.append(
                prediction
            )

        else:

            prediction_history.append(
                "UNCERTAIN"
            )

        # --------------------------------
        # STABLE GESTURE DETECTION
        # --------------------------------

        if len(prediction_history) >= 5:

            most_common, count = Counter(
                prediction_history
            ).most_common(1)[0]

            if (
                count >= 5
                and most_common != "UNCERTAIN"
            ):

                gesture_name = most_common

            else:

                gesture_name = "DETECTING..."

        else:

            gesture_name = "DETECTING..."

    else:

        prediction_history.clear()

    # --------------------------------
    # DISPLAY RESULTS
    # --------------------------------

    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 155),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        frame,
        "GESTURE RECOGNITION - MLP",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"GESTURE: {gesture_name}",
        (15, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"CONFIDENCE: {confidence * 100:.1f}%",
        (15, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press Q to Quit",
        (15, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    # --------------------------------
    # SHOW CAMERA WINDOW
    # --------------------------------

    cv2.imshow(
        "Live Gesture Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --------------------------------
# CLEANUP
# --------------------------------

cap.release()

hands.close()

cv2.destroyAllWindows()

print("Gesture Recognition Stopped!")
