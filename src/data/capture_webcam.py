import argparse
import csv
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
from uuid import uuid4

import cv2


ROOT = Path("data/custom")

CLASSES = {
    "0": "idle",
    "1": "play",
    "2": "pause",
    "3": "next",
    "4": "previous",
    "5": "mute",
    "6": "unmute",
}

TARGETS = {
    label: 600 if label == "idle" else 100
    for label in CLASSES.values()
}

CAPTURE_INTERVAL = 1.5


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--participant", required=True
    )

    parser.add_argument(
        "--camera", type=int, default=0
    )

    args = parser.parse_args()

    participant = args.participant

    if not re.fullmatch(r"[A-Za-z0-9_-]+", participant):
        parser.error("Invalid participant ID")

    session = (
        datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_" + uuid4().hex[:8]
    )

    session_dir = ROOT / participant / session

    for label in CLASSES.values():
        (session_dir / label).mkdir(
            parents=True, exist_ok=True
        )

    manifest = session_dir / "manifest.csv"

    counts = Counter()
    current_class = "idle"
    auto_capture = False
    last_capture = 0.0

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open webcam")

    print("Participant:", participant)
    print("Session:", session)
    print("Output:", session_dir)
    print("\nControls:")

    for key, label in CLASSES.items():
        print(f"{key}: {label}")

    print("SPACE: Capture image")
    print("A: Toggle automatic capture")
    print("Q: Quit")

    try:
        with manifest.open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "image_path",
                "participant_id",
                "session_id",
                "label",
                "timestamp_utc",
                "width",
                "height",
                "source",
            ])

            def save_image(frame):
                filename = f"{uuid4().hex}.jpg"

                destination = (
                    session_dir
                    / current_class
                    / filename
                )

                success = cv2.imwrite(
                    str(destination),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95]
                )

                if not success:
                    print("Image capture failed")
                    return

                height, width = frame.shape[:2]

                writer.writerow([
                    destination.relative_to(ROOT).as_posix(),
                    participant,
                    session,
                    current_class,
                    datetime.now(timezone.utc).isoformat(),
                    width,
                    height,
                    "custom_webcam",
                ])

                file.flush()

                counts[current_class] += 1

                print(
                    f"Saved {current_class}: "
                    f"{counts[current_class]}"
                )

            while True:
                ret, frame = cap.read()

                if not ret:
                    print("Unable to read webcam frame")
                    break

                now = time.monotonic()

                if (
                    auto_capture
                    and now - last_capture >= CAPTURE_INTERVAL
                ):
                    save_image(frame)
                    last_capture = now

                # Mirror the preview only.
                # Saved images remain unmodified.
                preview = cv2.flip(frame, 1)

                mode = (
                    "AUTO" if auto_capture else "MANUAL"
                )

                lines = [
                    "KINESIS | Dataset Capture",
                    f"Class: {current_class.upper()}",
                    f"Session count: {counts[current_class]}",
                    f"Training target: {TARGETS[current_class]}",
                    f"Total captured: {sum(counts.values())}",
                    f"Mode: {mode}",
                ]

                cv2.rectangle(
                    preview,
                    (0, 0),
                    (preview.shape[1], 160),
                    (20, 20, 20),
                    -1
                )

                for i, line in enumerate(lines):
                    cv2.putText(
                        preview,
                        line,
                        (12, 23 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (80, 255, 120),
                        1,
                        cv2.LINE_AA
                    )

                cv2.imshow("Kinesis Capture", preview)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break

                if chr(key) in CLASSES:
                    current_class = CLASSES[chr(key)]

                    # Avoid accidentally capturing
                    # transitions between gestures.
                    auto_capture = False

                    print(
                        "Selected:", current_class
                    )

                elif key == ord(" "):
                    save_image(frame)
                    last_capture = time.monotonic()

                elif key in (ord("a"), ord("A")):
                    auto_capture = not auto_capture
                    last_capture = time.monotonic()

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nSession summary")
    print("-" * 30)

    for label in CLASSES.values():
        print(f"{label:<12} {counts[label]:>5}")

    print("-" * 30)
    print("Total:", sum(counts.values()))
    print("Manifest:", manifest)


if __name__ == "__main__":
    main()
