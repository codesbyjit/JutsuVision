import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import json
from datetime import datetime

HAND_SIGNS = ["Tiger", "Snake", "Ram", "Dragon", "Bird", "Ox", "Horse", "Monkey"]
DATA_DIR = "jutsu_data"
os.makedirs(DATA_DIR, exist_ok=True)

base_options = python.BaseOptions(model_asset_path="/tmp/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)


def get_hand_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = detector.detect(mp_image)
    if results.hand_landmarks:
        landmarks = results.hand_landmarks[0]
        coords = []
        for lm in landmarks:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords)
    return None


def collect_data():
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)

    print("=" * 50)
    print("JUTSU HAND SIGN DATA COLLECTION")
    print("=" * 50)
    print(f"Signs: {HAND_SIGNS}")
    print("\nControls:")
    print("  0-7 : Select hand sign to record")
    print("  SPACE: Start/stop recording for selected sign")
    print("  Q    : Quit")
    print("=" * 50)

    current_sign = 0
    recording = False
    samples = {sign: [] for sign in HAND_SIGNS}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        landmarks = get_hand_landmarks(frame)

        if landmarks is not None:
            if recording:
                samples[HAND_SIGNS[current_sign]].append(landmarks.tolist())

        cv2.rectangle(frame, (10, 10), (500, 120), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Sign: {HAND_SIGNS[current_sign]}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Recording: {'ON' if recording else 'OFF'}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255) if recording else (255, 255, 255),
            2,
        )

        for i, sign in enumerate(HAND_SIGNS):
            color = (0, 255, 0) if i == current_sign else (100, 100, 100)
            cv2.putText(
                frame,
                f"{i}:{sign[:3]}",
                (20 + i * 80, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        cv2.imshow("Jutsu Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in [ord(str(i)) for i in range(8)]:
            current_sign = int(chr(key))
            recording = False
        elif key == ord(" "):
            recording = not recording

    cap.release()
    cv2.destroyAllWindows()

    dataset = {
        "labels": HAND_SIGNS,
        "data": {sign: samples[sign] for sign in HAND_SIGNS},
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(DATA_DIR, f"jutsu_dataset_{timestamp}.json")
    with open(filepath, "w") as f:
        json.dump(dataset, f)

    print(f"\nDataset saved to: {filepath}")
    total = sum(len(samples[s]) for s in HAND_SIGNS)
    print(f"Total samples: {total}")
    for sign in HAND_SIGNS:
        print(f"  {sign}: {len(samples[sign])} samples")


if __name__ == "__main__":
    collect_data()
