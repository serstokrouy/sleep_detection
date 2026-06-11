"""Training utilities for LBPH employee face recognition."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()


FACE_SIZE = int(os.getenv("FACE_SIZE", "160"))
KNOWN_FACES_DIR = Path(os.getenv("KNOWN_FACES_DIR", "known_faces"))
TRAINER_PATH = Path(os.getenv("TRAINER_PATH", "trainer.yml"))
PEOPLE_PATH = Path(os.getenv("PEOPLE_PATH", "people.json"))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_people_mapping(path: str | Path = PEOPLE_PATH) -> dict[str, dict[str, str]]:
    """Load the label-to-person mapping from a JSON file."""
    mapping_path = Path(path)

    if not mapping_path.exists():
        return {}

    with mapping_path.open("r", encoding="utf-8") as file:
        data: Any = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid people mapping in {mapping_path}")

    return {
        str(label): {
            "id": str(person["id"]),
            "name": str(person["name"]),
        }
        for label, person in data.items()
    }


def _parse_employee_folder(folder_name: str) -> tuple[str, str]:
    """Parse an employee folder name formatted as employee_id_employee_name."""
    employee_id, separator, employee_name = folder_name.partition("_")

    if not separator or not employee_id or not employee_name:
        raise ValueError(
            f"Invalid employee folder '{folder_name}'. Expected id_name."
        )

    return employee_id, employee_name.replace("_", " ")


def _load_training_images(
    known_faces_dir: Path,
    face_size: int,
) -> tuple[list[np.ndarray], list[int], dict[str, dict[str, str]]]:
    """Read face samples and build labels for LBPH training."""
    faces: list[np.ndarray] = []
    labels: list[int] = []
    people: dict[str, dict[str, str]] = {}
    seen_employee_ids: set[str] = set()

    if not known_faces_dir.exists():
        raise FileNotFoundError(f"Known faces folder not found: {known_faces_dir}")

    employee_folders = [
        path for path in sorted(known_faces_dir.iterdir())
        if path.is_dir()
    ]

    if not employee_folders:
        raise ValueError(f"No employee folders found in {known_faces_dir}")

    for label, folder in enumerate(employee_folders):
        employee_id, employee_name = _parse_employee_folder(folder.name)

        if employee_id in seen_employee_ids:
            raise ValueError(f"Duplicate employee ID found: {employee_id}")

        seen_employee_ids.add(employee_id)
        people[str(label)] = {
            "id": employee_id,
            "name": employee_name,
        }

        for image_path in sorted(folder.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue

            image = cv2.resize(image, (face_size, face_size))
            image = cv2.equalizeHist(image)
            faces.append(image)
            labels.append(label)

    if not faces:
        raise ValueError("Training dataset is empty. Register faces first.")

    return faces, labels, people


def train_recognizer(
    known_faces_dir: str | Path = KNOWN_FACES_DIR,
    trainer_path: str | Path = TRAINER_PATH,
    people_path: str | Path = PEOPLE_PATH,
    face_size: int = FACE_SIZE,
) -> dict[str, dict[str, str]]:
    """Train LBPH recognizer and write trainer.yml plus people.json."""
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV face module is missing. Install opencv-contrib-python."
        )

    known_faces_path = Path(known_faces_dir)
    trainer_output_path = Path(trainer_path)
    people_output_path = Path(people_path)

    faces, labels, people = _load_training_images(known_faces_path, face_size)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels, dtype=np.int32))

    trainer_output_path.parent.mkdir(parents=True, exist_ok=True)
    people_output_path.parent.mkdir(parents=True, exist_ok=True)

    recognizer.write(str(trainer_output_path))

    with people_output_path.open("w", encoding="utf-8") as file:
        json.dump(people, file, indent=2)

    return people


def main() -> None:
    """Train the recognizer from existing known_faces samples."""
    people = train_recognizer()
    print(f"Training complete. Registered employees: {len(people)}")
    print(f"Saved model: {TRAINER_PATH}")
    print(f"Saved mapping: {PEOPLE_PATH}")


if __name__ == "__main__":
    main()
