import cv2
import mediapipe as mp
import numpy as np
import time
import csv
import requests
import os
import sys
from datetime import datetime
from dotenv import load_dotenv

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
from ultralytics import YOLO
from ear_utils import *
from train import load_people_mapping

# =====================
# Configuration
# =====================
load_dotenv("settings.env")

EAR_THRESHOLD = 0.22
SLEEP_TIME = 10  # seconds
FACE_SIZE = (160, 160)
FACE_CONFIDENCE_THRESHOLD = 70
TRAINER_PATH = os.getenv("TRAINER_PATH", "trainer.yml")
PEOPLE_PATH = os.getenv("PEOPLE_PATH", "people.json")
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "1280"))
FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", "720"))
FLIP_HORIZONTAL = os.getenv("FLIP_HORIZONTAL", "true").lower() == "true"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_TOKEN", "YOUR_BOT_TOKEN")
CHAT_ID = os.getenv("CHAT_ID", "YOUR_CHAT_ID")


def handle_keyboard_interrupt(exc_type, exc_value, exc_traceback):
    if exc_type is KeyboardInterrupt:
        print("\nStopped by user.")

        if "cap" in globals():
            cap.release()

        if "face_landmarker" in globals():
            face_landmarker.close()

        cv2.destroyAllWindows()
        return

    sys.__excepthook__(exc_type, exc_value, exc_traceback)


sys.excepthook = handle_keyboard_interrupt


def face_image_from_landmarks(person, landmarks):
    h, w, _ = person.shape
    points = np.array([
        (int(pt.x * w), int(pt.y * h))
        for pt in landmarks
    ])

    x, y, face_w, face_h = cv2.boundingRect(points)
    margin = int(max(face_w, face_h) * 0.25)

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(w, x + face_w + margin)
    y2 = min(h, y + face_h + margin)

    face = person[y1:y2, x1:x2]

    if face.size == 0:
        return None

    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, FACE_SIZE)
    gray = cv2.equalizeHist(gray)
    return gray


def load_face_recognizer():
    if not os.path.exists(TRAINER_PATH) or not os.path.exists(PEOPLE_PATH):
        return None, {}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_PATH)
    people = load_people_mapping(PEOPLE_PATH)
    return recognizer, people


def recognize_face(face_image, recognizer, people):
    if recognizer is None or face_image is None:
        return None

    label, confidence = recognizer.predict(face_image)

    if confidence > FACE_CONFIDENCE_THRESHOLD:
        return None

    person = people.get(str(label))

    if person is None:
        return None

    return {
        "id": person["id"],
        "name": person["name"],
        "confidence": confidence
    }

# =====================
# Telegram Notification
# =====================
def send_telegram(message):
    if TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN":
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"

    data = {
        "chat_id": CHAT_ID,
        "text": message
    }

    requests.post(url, data=data, timeout=10)


def send_telegram_photo(frame, caption):
    if TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN":
        return

    ok, image = cv2.imencode(".jpg", frame)

    if not ok:
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"

    data = {
        "chat_id": CHAT_ID,
        "caption": caption
    }

    files = {
        "photo": ("sleep_alert.jpg", image.tobytes(), "image/jpeg")
    }

    requests.post(url, data=data, files=files, timeout=20)


# =====================
# Load YOLO
# =====================
model = YOLO("models/yolov8n.pt")
face_recognizer, known_people = load_face_recognizer()

# =====================
# MediaPipe
# =====================
face_landmarker_options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
face_landmarker = vision.FaceLandmarker.create_from_options(
    face_landmarker_options
)

# =====================
# Camera
# =====================
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError(
        f"Cannot open webcam camera index {CAMERA_INDEX}. "
        "Try CAMERA_INDEX=1 in settings.env if you use an external webcam."
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

sleep_start = {}
alert_sent = {}

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame from webcam.")
        break

    if FLIP_HORIZONTAL:
        frame = cv2.flip(frame, 1)

    results = model.track(
        frame,
        persist=True,
        verbose=False
    )

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        for box, track_id, cls in zip(boxes, ids, classes):

            if int(cls) != 0:
                continue  # Only detect person

            x1, y1, x2, y2 = map(int, box)

            person = frame[y1:y2, x1:x2]

            if person.size == 0:
                continue

            rgb = cv2.cvtColor(
                person,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            face_results = face_landmarker.detect(mp_image)

            status = "Awake"
            display_name = f"Person {int(track_id)}"
            person_identity = display_name

            if face_results.face_landmarks:

                landmarks = face_results.face_landmarks[0]
                face_image = face_image_from_landmarks(person, landmarks)
                known_person = recognize_face(
                    face_image,
                    face_recognizer,
                    known_people
                )

                if known_person is not None:
                    display_name = (
                        f"{known_person['name']} ({known_person['id']})"
                    )
                    person_identity = display_name

                h, w, _ = person.shape

                left_eye = []
                right_eye = []

                for idx in LEFT_EYE:
                    pt = landmarks[idx]

                    left_eye.append(
                        (int(pt.x * w),
                         int(pt.y * h))
                    )

                for idx in RIGHT_EYE:
                    pt = landmarks[idx]

                    right_eye.append(
                        (int(pt.x * w),
                         int(pt.y * h))
                    )

                ear_left = eye_aspect_ratio(left_eye)
                ear_right = eye_aspect_ratio(right_eye)

                ear = (ear_left + ear_right) / 2

                if ear < EAR_THRESHOLD:

                    if track_id not in sleep_start:
                        sleep_start[track_id] = time.time()

                    duration = time.time() - sleep_start[track_id]

                    if duration > SLEEP_TIME:

                        status = "SLEEPING"

                        if track_id not in alert_sent:

                            alert_message = (
                                f"Warning: {person_identity} is sleeping! "
                                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                            )

                            alert_frame = frame.copy()

                            cv2.rectangle(
                                alert_frame,
                                (x1, y1),
                                (x2, y2),
                                (0, 0, 255),
                                2
                            )

                            cv2.putText(
                                alert_frame,
                                f"{person_identity} SLEEPING",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 0, 255),
                                2
                            )

                            # send_telegram(alert_message)

                            send_telegram_photo(alert_frame, alert_message)

                            alert_sent[track_id] = True

                            with open(
                                "output/sleep_log.csv",
                                "a",
                                newline=""
                            ) as f:

                                writer = csv.writer(f)

                                writer.writerow([
                                    time.strftime(
                                        "%Y-%m-%d %H:%M:%S"
                                    ),
                                    int(track_id),
                                    person_identity,
                                    duration
                                ])

                else:
                    sleep_start.pop(track_id, None)
                    alert_sent.pop(track_id, None)

            color = (0, 255, 0)

            if status == "SLEEPING":
                color = (0, 0, 255)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{display_name} {status}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    cv2.imshow(
        "Office Sleep Detection",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break


cap.release()
face_landmarker.close()
cv2.destroyAllWindows()
