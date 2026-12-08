
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------
# PROJECT PATHS
# ---------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_FILE = os.path.join(
    BASE_DIR,
    "data",
    "gesture_data.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "gesture_mlp.joblib"
)

# ---------------------------------
# LOAD DATASET
# ---------------------------------

print("\nLoading Gesture Dataset...")

if not os.path.exists(DATA_FILE):
    print("ERROR: Dataset file not found!")
    raise SystemExit

data = pd.read_csv(DATA_FILE)

feature_columns = [
    f"feature_{i}"
    for i in range(63)
]

required_columns = feature_columns + ["label"]

if not all(
    col in data.columns
    for col in required_columns
):
    print("ERROR: Dataset columns are incorrect!")
    raise SystemExit

data = data[required_columns].dropna()

print("\nDataset Loaded Successfully!")

print("Total Samples:", len(data))

print("\nGesture Samples:")
print(data["label"].value_counts())

# ---------------------------------
# SEPARATE FEATURES AND LABELS
# ---------------------------------

X = data[feature_columns]

y = data["label"]

if y.nunique() < 2:
    print("ERROR: Need at least 2 gestures!")
    raise SystemExit

if y.value_counts().min() < 10:
    print("ERROR: Need at least 10 samples per gesture!")
    raise SystemExit

# ---------------------------------
# TRAIN TEST SPLIT
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ---------------------------------
# CREATE MLP MODEL
# ---------------------------------

model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "mlp",
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42
        )
    )
])

# ---------------------------------
# TRAIN MODEL
# ---------------------------------

print("\nTraining MLP Model...")

model.fit(
    X_train,
    y_train
)

print("\nMODEL TRAINING COMPLETED!")

# ---------------------------------
# TEST MODEL
# ---------------------------------

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nMODEL ACCURACY:")

print(
    f"{accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# ---------------------------------
# SAVE TRAINED MODEL
# ---------------------------------

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_FILE
)

print("\nMODEL SAVED SUCCESSFULLY!")

print("\nModel Location:")
print(MODEL_FILE)

print("\nAvailable Gestures:")

for gesture in model.classes_:
    print("-", gesture)

print("\nREADY FOR LIVE RECOGNITION!")
