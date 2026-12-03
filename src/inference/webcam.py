"""Preview gestures or control VLC with confirmed gestures and an idle release."""

import argparse
import json
import time
import textwrap
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import CLASSES
from src.control.gestures import GestureSettings
from src.control.media import MediaError, MprisPlayer, list_players
from src.control.session import ControlSession
from src.data.dataset import image_transform
from src.models.resnet import load_model


def frame_tensor(frame_bgr, transform):
    """Convert an untouched camera frame to the RGB tensor used in training."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return transform(Image.fromarray(rgb)).unsqueeze(0)


@torch.inference_mode()
def predict_frame(model, frame_bgr, transform):
    return model(frame_tensor(frame_bgr, transform)).softmax(1)[0].cpu().numpy()


def preview_frame(frame_bgr, probabilities, inference_ms, controls=None):
    # Only the displayed video is mirrored. The model sees the original frame.
    video = cv2.flip(frame_bgr, 1)
    height, width = video.shape[:2]
    panel_width = 350 if controls else 270
    canvas = np.full((max(height, 580 if controls else 410), width + panel_width, 3),
                     (28, 25, 23), dtype=np.uint8)
    canvas[:height, :width] = video
    x = width + 15
    predicted = int(np.argmax(probabilities))

    def text(value, y, color=(230, 230, 230), size=0.52):
        cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 1, cv2.LINE_AA)

    text("KINESIS | Music control" if controls else "KINESIS | Gesture preview", 28)
    text(CLASSES[predicted].upper(), 65, (100, 230, 150), 0.8)
    text(f"Confidence: {probabilities[predicted]:.1%}", 92)
    for index, (label, probability) in enumerate(zip(CLASSES, probabilities)):
        y = 125 + index * 32
        text(label, y)
        text_x = x + 180
        cv2.putText(canvas, f"{probability:.0%}", (text_x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x, y + 5), (x + 235, y + 11), (60, 60, 60), -1)
        length = round(235 * float(probability))
        if length:
            color = (100, 230, 150) if index == predicted else (170, 135, 95)
            cv2.rectangle(canvas, (x, y + 5), (x + length, y + 11), color, -1)
    if controls:
        mode = controls.player.name.removeprefix('org.mpris.MediaPlayer2.') if controls.player else 'DRY RUN'
        text(f"Player: {mode}"[:43], 363, size=0.46)
        text(controls.status, 392, (100, 230, 150), 0.50)
        cv2.rectangle(canvas, (x, 403), (x + 315, 411), (60, 60, 60), -1)
        if controls.gate.progress:
            cv2.rectangle(canvas, (x, 403), (x + round(315 * controls.gate.progress), 411), (100, 230, 150), -1)
        for index, line in enumerate(textwrap.wrap(controls.last_action, width=44)[:2]):
            text(line, 439 + index * 20, size=0.44)
        text('Lower hand between commands', 490, size=0.46)
        text('Space: suspend / resume controls', 516, size=0.46)
        text(f'Q / Esc: quit | Inference: {inference_ms:.0f} ms', 549, size=0.43)
    else:
        text(f"Inference: {inference_ms:.0f} ms", 370)
        text("Q / Esc: quit", 397)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--image", type=Path, help="Predict one image and print JSON instead of opening a camera")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--control', action='store_true', help='Send confirmed gestures to the selected music player')
    modes.add_argument('--dry-run', action='store_true', help='Show confirmed commands without connecting a player')
    parser.add_argument('--player', default='vlc', help='MPRIS player name, default: vlc')
    parser.add_argument('--list-players', action='store_true', help='List available MPRIS names and exit')
    parser.add_argument('--confidence', type=float, default=0.8)
    parser.add_argument('--confirm-frames', type=int, default=4)
    parser.add_argument('--hold-seconds', type=float, default=0.6)
    parser.add_argument('--cooldown', type=float, default=1.5)
    args = parser.parse_args()
    if args.list_players:
        try:
            print('\n'.join(list_players()) or 'No players found. Open VLC with a playlist first.')
        except MediaError as error:
            parser.exit(1, f'{error}\n')
        return
    if not args.checkpoint:
        parser.error('--checkpoint is required')
    if args.image and (args.control or args.dry_run):
        parser.error('--image cannot be combined with --control or --dry-run')
    if args.threads < 1 or args.camera < 0:
        parser.error("threads must be positive and camera must be nonnegative")
    try:
        settings = GestureSettings(confidence=args.confidence, confirm_frames=args.confirm_frames,
                                   hold_seconds=args.hold_seconds, cooldown_seconds=args.cooldown)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(args.threads)
    model, checkpoint = load_model(args.checkpoint, torch.device("cpu"))
    transform = image_transform(training=False)
    if args.image:
        with Image.open(args.image) as image:
            rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
        probabilities = predict_frame(model, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), transform)
        index = int(np.argmax(probabilities))
        print(json.dumps({"image": str(args.image), "checkpoint": str(args.checkpoint),
                          "epoch": checkpoint["epoch"], "prediction": CLASSES[index],
                          "confidence": float(probabilities[index]),
                          "probabilities": dict(zip(CLASSES, map(float, probabilities)))}, indent=2))
        return

    # Warm up the model before showing the live view.
    predict_frame(model, np.zeros((480, 640, 3), dtype=np.uint8), transform)
    controls = None
    if args.control or args.dry_run:
        try:
            controls = ControlSession(MprisPlayer(args.player) if args.control else None, settings)
        except MediaError as error:
            parser.exit(1, f'{error}\n')
    camera = cv2.VideoCapture(args.camera)
    window = "Kinesis gesture preview"
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {args.camera}; check the device or try --camera 1")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        print(f"Loaded {args.checkpoint} (epoch {checkpoint['epoch']}). Press Q or Esc to close.", flush=True)
        if controls:
            print('Lower your hand to arm controls; hold a gesture, then return to idle. Space suspends controls.', flush=True)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera stopped returning frames")
            started = time.perf_counter()
            probabilities = predict_frame(model, frame, transform)
            inference_ms = (time.perf_counter() - started) * 1000
            # Handle stop/suspend keys before any new command is dispatched.
            cv2.imshow(window, preview_frame(frame, probabilities, inference_ms, controls))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if controls:
                if key == ord(' '):
                    controls.toggle()
                controls.update(probabilities, time.monotonic())
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if controls:
            controls.close()


if __name__ == "__main__":
    main()
