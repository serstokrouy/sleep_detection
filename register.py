"""Employee face registration app for Office Sleep Detection."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from dotenv import load_dotenv
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from train import train_recognizer

load_dotenv()


@dataclass(frozen=True)
class RegistrationConfig:
    """Runtime configuration for employee registration."""

    sample_count: int = int(os.getenv("SAMPLE_COUNT", "50"))
    face_size: int = int(os.getenv("FACE_SIZE", "160"))
    known_faces_dir: Path = Path(os.getenv("KNOWN_FACES_DIR", "known_faces"))
    model_path: Path = Path(
        os.getenv("FACE_LANDMARKER_MODEL", "models/face_landmarker.task")
    )
    camera_index: int = int(os.getenv("CAMERA_INDEX", "0"))
    min_face_size: int = int(os.getenv("MIN_FACE_SIZE", "80"))
    trainer_path: Path = Path(os.getenv("TRAINER_PATH", "trainer.yml"))
    people_path: Path = Path(os.getenv("PEOPLE_PATH", "people.json"))
    recordings_dir: Path = Path(os.getenv("RECORDINGS_DIR", "recordings"))
    frame_width: int = int(os.getenv("FRAME_WIDTH", "1280"))
    frame_height: int = int(os.getenv("FRAME_HEIGHT", "720"))
    flip_horizontal: bool = os.getenv("FLIP_HORIZONTAL", "true").lower() == "true"
    record_sample_interval: float = float(
        os.getenv("RECORD_SAMPLE_INTERVAL", "0.25")
    )


@dataclass(frozen=True)
class DetectedFace:
    """A detected face with landmarks and bounding box."""

    landmarks: list[object]
    bbox: tuple[int, int, int, int]


def sanitize_name(value: str) -> str:
    """Convert a display name to a safe folder-name component."""
    sanitized = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    return sanitized.strip("_")


def validate_employee_id(employee_id: str) -> str:
    """Validate and normalize an employee ID."""
    normalized = employee_id.strip()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", normalized):
        raise ValueError(
            "Employee ID can contain only letters, numbers, underscore, or dash."
        )

    return normalized


def create_employee_folder(
    employee_id: str,
    employee_name: str,
    known_faces_dir: Path,
) -> Path:
    """Create an employee sample folder and reject duplicate employee IDs."""
    known_faces_dir.mkdir(parents=True, exist_ok=True)
    safe_employee_name = sanitize_name(employee_name)

    if not safe_employee_name:
        raise ValueError("Employee name cannot be empty.")

    for folder in known_faces_dir.iterdir():
        if folder.is_dir() and folder.name.partition("_")[0] == employee_id:
            raise FileExistsError(f"Employee ID already registered: {employee_id}")

    folder = known_faces_dir / f"{employee_id}_{safe_employee_name}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def _bbox_from_landmarks(
    landmarks: list[object],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Build a pixel bounding box from normalized MediaPipe landmarks."""
    points = np.array([
        (int(point.x * width), int(point.y * height))
        for point in landmarks
    ])
    x, y, w, h = cv2.boundingRect(points)
    return x, y, x + w, y + h


def detect_face(
    frame: np.ndarray,
    face_landmarker: vision.FaceLandmarker,
) -> tuple[DetectedFace | None, str]:
    """Detect exactly one face using MediaPipe Face Landmarker."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = face_landmarker.detect(image)
    face_count = len(result.face_landmarks)

    if face_count == 0:
        return None, "No face detected."

    if face_count > 1:
        return None, "Multiple faces detected. Capture one person only."

    height, width, _ = frame.shape
    landmarks = result.face_landmarks[0]
    bbox = _bbox_from_landmarks(landmarks, width, height)
    return DetectedFace(landmarks=list(landmarks), bbox=bbox), ""


def preprocess_face(
    frame: np.ndarray,
    detected_face: DetectedFace,
    face_size: int,
    min_face_size: int,
) -> tuple[np.ndarray | None, str]:
    """Crop a landmark face region and normalize it for LBPH training."""
    height, width, _ = frame.shape
    x1, y1, x2, y2 = detected_face.bbox
    face_width = x2 - x1
    face_height = y2 - y1

    if face_width < min_face_size or face_height < min_face_size:
        return None, "Face is too small. Move closer to the camera."

    margin = int(max(face_width, face_height) * 0.25)
    crop_x1 = max(0, x1 - margin)
    crop_y1 = max(0, y1 - margin)
    crop_x2 = min(width, x2 + margin)
    crop_y2 = min(height, y2 + margin)

    face = frame[crop_y1:crop_y2, crop_x1:crop_x2]

    if face.size == 0:
        return None, "Face crop failed. Try again."

    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (face_size, face_size))
    gray = cv2.equalizeHist(gray)
    return gray, ""


def save_face_sample(
    face_image: np.ndarray,
    employee_folder: Path,
    sample_number: int,
) -> Path:
    """Save one preprocessed face sample as JPG."""
    filename = f"sample_{sample_number:03d}_{int(time.time() * 1000)}.jpg"
    path = employee_folder / filename

    if not cv2.imwrite(str(path), face_image):
        raise IOError(f"Failed to save face sample: {path}")

    return path


def create_video_writer(
    recordings_dir: Path,
    employee_id: str,
    employee_name: str,
    frame_width: int,
    frame_height: int,
    fps: float,
) -> tuple[cv2.VideoWriter, Path]:
    """Create a video writer for a registration recording."""
    recordings_dir.mkdir(parents=True, exist_ok=True)
    safe_employee_name = sanitize_name(employee_name)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    video_path = (
        recordings_dir
        / f"{employee_id}_{safe_employee_name}_{timestamp}.mp4"
    )
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(video_path),
        fourcc,
        fps,
        (frame_width, frame_height),
    )

    if not writer.isOpened():
        raise RuntimeError(f"Failed to create video recording: {video_path}")

    return writer, video_path


class EmployeeFaceRegistrationApp:
    """Interactive webcam application for employee face registration."""

    def __init__(self, config: RegistrationConfig) -> None:
        """Initialize the registration application."""
        self.config = config

        if not self.config.model_path.exists():
            raise FileNotFoundError(
                f"Missing MediaPipe model: {self.config.model_path}"
            )

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.config.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.face_landmarker.close()

    def run(self, employee_id: str, employee_name: str) -> None:
        """Run webcam registration for one employee."""
        capture = cv2.VideoCapture(self.config.camera_index)

        if not capture.isOpened():
            raise RuntimeError("Camera not found or cannot be opened.")

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)

        employee_folder = create_employee_folder(
            employee_id,
            employee_name,
            self.config.known_faces_dir,
        )

        sample_number = 0
        warning = "Press SPACE to capture or R to record."
        is_recording = False
        last_record_sample_time = 0.0
        video_writer: cv2.VideoWriter | None = None
        video_path: Path | None = None

        try:
            while sample_number < self.config.sample_count:
                ok, frame = capture.read()

                if not ok:
                    raise RuntimeError("Failed to read from camera.")

                if self.config.flip_horizontal:
                    frame = cv2.flip(frame, 1)

                raw_frame = frame.copy()
                detected_face, detect_warning = detect_face(
                    raw_frame,
                    self.face_landmarker,
                )

                if detected_face is not None:
                    x1, y1, x2, y2 = detected_face.bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                if is_recording and video_writer is not None:
                    video_writer.write(raw_frame)
                    now = time.monotonic()

                    elapsed = now - last_record_sample_time

                    if elapsed >= self.config.record_sample_interval:
                        sample_number, warning = self._capture_sample(
                            raw_frame,
                            detected_face,
                            detect_warning,
                            employee_folder,
                            sample_number,
                        )
                        last_record_sample_time = now

                self._draw_overlay(
                    frame,
                    employee_id,
                    employee_name,
                    sample_number,
                    is_recording,
                    warning if not detect_warning else detect_warning,
                )

                cv2.imshow("Employee Face Registration", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    warning = "Registration cancelled."
                    break

                if key == ord("r"):
                    if is_recording:
                        is_recording = False

                        if video_writer is not None:
                            video_writer.release()
                            video_writer = None

                        warning = f"Recording saved: {video_path}"
                    else:
                        frame_height, frame_width, _ = frame.shape
                        fps = capture.get(cv2.CAP_PROP_FPS)

                        if fps <= 0:
                            fps = 20.0

                        video_writer, video_path = create_video_writer(
                            self.config.recordings_dir,
                            employee_id,
                            employee_name,
                            frame_width,
                            frame_height,
                            fps,
                        )
                        is_recording = True
                        last_record_sample_time = 0.0
                        warning = "Recording ON. Move your face slowly."

                    continue

                if key != ord(" "):
                    continue

                sample_number, warning = self._capture_sample(
                    raw_frame,
                    detected_face,
                    detect_warning,
                    employee_folder,
                    sample_number,
                )

            if sample_number == self.config.sample_count:
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None

                train_recognizer(
                    known_faces_dir=self.config.known_faces_dir,
                    trainer_path=self.config.trainer_path,
                    people_path=self.config.people_path,
                    face_size=self.config.face_size,
                )
                print("Registration complete.")
                print(f"Saved samples: {employee_folder}")
                print(f"Saved trainer: {self.config.trainer_path}")
                print(f"Saved people mapping: {self.config.people_path}")
            else:
                print(warning)
                print(f"Collected {sample_number}/{self.config.sample_count} samples.")
        finally:
            if video_writer is not None:
                video_writer.release()

            capture.release()
            cv2.destroyAllWindows()

    def _capture_sample(
        self,
        frame: np.ndarray,
        detected_face: DetectedFace | None,
        detect_warning: str,
        employee_folder: Path,
        sample_number: int,
    ) -> tuple[int, str]:
        """Save one valid face sample from the current frame."""
        if detected_face is None:
            return sample_number, detect_warning

        face_image, preprocess_warning = preprocess_face(
            frame,
            detected_face,
            self.config.face_size,
            self.config.min_face_size,
        )

        if face_image is None:
            return sample_number, preprocess_warning

        next_sample_number = sample_number + 1
        save_face_sample(face_image, employee_folder, next_sample_number)
        return next_sample_number, f"Captured sample {next_sample_number}."

    def _draw_overlay(
        self,
        frame: np.ndarray,
        employee_id: str,
        employee_name: str,
        sample_number: int,
        is_recording: bool,
        warning: str,
    ) -> None:
        """Draw registration status and instructions on the preview frame."""
        lines = [
            f"Employee ID: {employee_id}",
            f"Employee Name: {employee_name}",
            f"Samples: {sample_number}/{self.config.sample_count}",
            f"Recording: {'ON' if is_recording else 'OFF'}",
            "SPACE: capture | R: record | Q: quit",
            warning,
        ]
        y = 30

        for index, line in enumerate(lines):
            color = (0, 255, 255) if index == len(lines) - 1 else (255, 255, 255)
            cv2.putText(
                frame,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )
            y += 28


def main() -> None:
    """Prompt for employee details and start registration."""
    try:
        employee_id = validate_employee_id(input("Employee ID: "))
        employee_name = input("Employee Name: ").strip()

        if not employee_name:
            raise ValueError("Employee name cannot be empty.")

        app = EmployeeFaceRegistrationApp(RegistrationConfig())

        try:
            app.run(employee_id, employee_name)
        finally:
            app.close()
    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
