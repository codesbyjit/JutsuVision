import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib
import json
import os
import websocket
import threading
import time
from collections import deque

MODEL_DIR = "models"
WS_URL = "ws://localhost:8080"

HAND_SIGNS = ["Tiger", "Snake", "Ram", "Dragon", "Bird", "Ox", "Horse", "Monkey"]

COMBOS = {
    "Fireball Jutsu": ["Snake", "Ram", "Tiger"],
    "Lightning Jutsu": ["Bird", "Tiger"],
    "Water Dragon": ["Dragon", "Horse", "Tiger"],
    "Shadow Clone": ["Monkey", "Ox", "Ram", "Tiger"],
}

FUSION_COMBOS = {
    "Fire Tornado": {"jutsu1": "Fireball Jutsu", "jutsu2": "Wind Jutsu"},
    "Storm Dragon": {"jutsu1": "Lightning Jutsu", "jutsu2": "Water Dragon"},
}

JUTSU_COSTS = {
    "Fireball Jutsu": 30,
    "Lightning Jutsu": 25,
    "Water Dragon": 35,
    "Shadow Clone": 50,
    "Fire Tornado": 60,
    "Storm Dragon": 70,
}

MAX_CHAKRA = 100
CHAKRA_REGEN = 0.5
SEQUENCE_TIMEOUT = 2.0
COMBO_WINDOW = 4


class JutsuRecognizer:
    def __init__(self, model_path=None, scaler_path=None, labels_path=None):
        self.model = joblib.load(
            model_path
            or os.path.join(
                MODEL_DIR,
                sorted(
                    [f for f in os.listdir(MODEL_DIR) if f.startswith("jutsu_model_")]
                )[-1],
            )
        )
        self.scaler = joblib.load(
            scaler_path
            or os.path.join(
                MODEL_DIR,
                sorted(
                    [f for f in os.listdir(MODEL_DIR) if f.startswith("jutsu_scaler_")]
                )[-1],
            )
        )
        with open(labels_path or os.path.join(MODEL_DIR, "labels.json"), "r") as f:
            self.labels = json.load(f)

        base_options = python.BaseOptions(model_asset_path="/tmp/hand_landmarker.task")
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
        self.detector = vision.HandLandmarker.create_from_options(options)

        self.sequence = deque(maxlen=COMBO_WINDOW)
        self.last_sign_time = time.time()
        self.current_combo = None
        self.last_jutsu = None
        self.jutsu_history = deque(maxlen=10)

        self.chakra = MAX_CHAKRA
        self.last_chakra_regen = time.time()

        self.ws = None
        self.ws_connected = False
        self.connect_websocket()

    def connect_websocket(self):
        def run_ws():
            try:
                self.ws = websocket.WebSocketApp(
                    WS_URL,
                    on_open=self.on_ws_open,
                    on_message=self.on_ws_message,
                    on_error=self.on_ws_error,
                    on_close=self.on_ws_close,
                )
                self.ws.run_forever()
            except:
                pass

        self.ws_thread = threading.Thread(target=run_ws, daemon=True)
        self.ws_thread.start()

    def on_ws_open(self, ws):
        self.ws_connected = True
        print("Unity WebSocket connected")

    def on_ws_message(self, ws, message):
        pass

    def on_ws_error(self, ws, error):
        self.ws_connected = False

    def on_ws_close(self, ws, close_status_code, close_msg):
        self.ws_connected = False

    def send_to_unity(self, jutsu_name, sign_sequence):
        if self.ws and self.ws_connected:
            try:
                data = json.dumps({"jutsu": jutsu_name, "sequence": sign_sequence})
                self.ws.send(data)
            except:
                pass

    def get_hand_landmarks(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.detector.detect(mp_image)
        if results.hand_landmarks:
            landmarks = results.hand_landmarks[0]
            coords = []
            for lm in landmarks:
                coords.extend([lm.x, lm.y, lm.z])
            return np.array(coords), landmarks
        return None, None

    def predict_sign(self, landmarks):
        if landmarks is None:
            return None
        scaled = self.scaler.transform([landmarks])
        pred = self.model.predict(scaled)[0]
        prob = self.model.predict_proba(scaled)[0].max()
        return self.labels[pred], prob

    def check_combo(self, sequence):
        seq_list = list(sequence)

        for combo_name, combo_seq in COMBOS.items():
            if len(seq_list) >= len(combo_seq):
                if seq_list[-len(combo_seq) :] == combo_seq:
                    return combo_name

        for fusion_name, fusion_info in FUSION_COMBOS.items():
            recent = list(self.jutsu_history)
            if fusion_info["jutsu1"] in recent and fusion_info["jutsu2"] in recent:
                return fusion_name

        return None

    def can_execute(self, jutsu_name):
        return self.chakra >= JUTSU_COSTS.get(jutsu_name, 20)

    def execute_jutsu(self, jutsu_name):
        if not self.can_execute(jutsu_name):
            return False

        cost = JUTSU_COSTS.get(jutsu_name, 20)
        self.chakra -= cost
        self.jutsu_history.append(jutsu_name)
        self.send_to_unity(jutsu_name, list(self.sequence))
        return True

    def update_chakra(self):
        now = time.time()
        if now - self.last_chakra_regen >= 1.0:
            self.chakra = min(MAX_CHAKRA, self.chakra + CHAKRA_REGEN)
            self.last_chakra_regen = now

    def recognize(self, frame):
        landmarks, hand_lm = self.get_hand_landmarks(frame)

        if landmarks is not None:
            sign, prob = self.predict_sign(landmarks)

            if prob > 0.85:
                now = time.time()
                if now - self.last_sign_time > SEQUENCE_TIMEOUT:
                    self.sequence.clear()

                if not self.sequence or self.sequence[-1] != sign:
                    self.sequence.append(sign)
                    self.last_sign_time = now

                combo = self.check_combo(self.sequence)
                if combo and combo != self.current_combo:
                    if self.execute_jutsu(combo):
                        self.current_combo = combo
                elif combo is None:
                    self.current_combo = None

                return sign, prob, hand_lm, list(self.sequence), self.current_combo

        return None, 0, None, list(self.sequence), None

    def draw_ui(self, frame, sign, prob, hand_lm, sequence, combo):
        h, w = frame.shape[:2]

        cv2.rectangle(frame, (10, h - 160), (400, h - 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (350, 130), (0, 0, 0), -1)

        if sign:
            color = (0, 255, 0) if prob > 0.9 else (0, 255, 255)
            cv2.putText(
                frame, f"Sign: {sign}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2
            )
            cv2.putText(
                frame,
                f"Conf: {prob * 100:.1f}%",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

        seq_str = " -> ".join(sequence[-4:]) if sequence else "None"
        cv2.putText(
            frame,
            f"Seq: {seq_str}",
            (20, h - 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2,
        )

        if combo:
            cv2.putText(
                frame,
                f"JUTSU: {combo}!",
                (20, h - 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 100, 255),
                3,
            )

        chakra_pct = self.chakra / MAX_CHAKRA
        chakra_color = (0, 255, 0) if chakra_pct > 0.3 else (0, 0, 255)
        cv2.rectangle(frame, (w - 220, h - 40), (w - 20, h - 20), (50, 50, 50), -1)
        cv2.rectangle(
            frame,
            (w - 220, h - 40),
            (w - 220 + int(200 * chakra_pct), h - 20),
            chakra_color,
            -1,
        )
        cv2.putText(
            frame,
            f"Chakra: {self.chakra:.0f}%",
            (w - 210, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        return frame


def run_inference(camera_id=0, model_path=None, scaler_path=None, labels_path=None):
    recognizer = JutsuRecognizer(model_path, scaler_path, labels_path)

    cap = cv2.VideoCapture(camera_id)
    cap.set(3, 1280)
    cap.set(4, 720)

    fps_counter = deque(maxlen=30)
    last_time = time.time()

    print("=" * 50)
    print("JUTSU VISION - REAL-TIME RECOGNITION")
    print("=" * 50)
    print("Press 'Q' to quit")
    print("=" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        sign, prob, hand_lm, sequence, combo = recognizer.recognize(frame)
        recognizer.update_chakra()

        frame = recognizer.draw_ui(frame, sign, prob, hand_lm, sequence, combo)

        now = time.time()
        fps = 1 / (now - last_time)
        fps_counter.append(fps)
        avg_fps = sum(fps_counter) / len(fps_counter)
        last_time = now

        frame_h, frame_w = frame.shape[:2]
        cv2.putText(
            frame,
            f"FPS: {avg_fps:.1f}",
            (frame_w - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Jutsu Vision", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys

    run_inference()
