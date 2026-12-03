"""Shared class order: checkpoints, manifests and inference must agree."""

CLASSES = ("idle", "play", "pause", "next", "previous", "mute", "unmute")
HAGRID_MAPPING = {
    "like": "play",
    "stop": "pause",
    "palm": "pause",
    "peace": "next",
    "peace_inverted": "next",
    "one": "previous",  # One raised index finger, matching the custom captures.
    "mute": "mute",
    "ok": "unmute",
}
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
