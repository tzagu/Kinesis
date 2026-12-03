"""Time-aware confirmation; one command per gesture, with an idle release."""

import math
from dataclasses import dataclass

from src.config import CLASSES


@dataclass(frozen=True)
class GestureSettings:
    confidence: float = 0.80
    margin: float = 0.20
    confirm_frames: int = 4
    hold_seconds: float = 0.60
    release_frames: int = 3
    release_seconds: float = 0.35
    cooldown_seconds: float = 1.50
    max_frame_gap: float = 0.75

    def __post_init__(self):
        for name in ('confidence', 'margin'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        for name in ('confirm_frames', 'release_frames'):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 2:
                raise ValueError(f'{name} must be an integer of at least 2')
        for name in ('hold_seconds', 'release_seconds', 'cooldown_seconds', 'max_frame_gap'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')


class GestureGate:
    def __init__(self, settings=None):
        self.settings = settings or GestureSettings()
        self.enabled = True
        self.last_action_at = -math.inf
        self.last_frame_at = None
        self.require_release()

    def _clear_candidate(self):
        self.candidate = None
        self.candidate_since = None
        self.frames = 0
        self.progress = 0.0

    def require_release(self):
        self.released = False
        self._clear_candidate()
        self.status = 'Show idle to arm'

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.require_release()
        self.last_frame_at = None
        if not enabled:
            self.status = 'Controls suspended'

    def update(self, probabilities, now):
        """Consume one fresh frame at a monotonic timestamp; return an action or None."""
        if not math.isfinite(now):
            raise ValueError('Frame timestamp must be finite')
        if not self.enabled:
            return None
        if self.last_frame_at is not None:
            if now <= self.last_frame_at or now - self.last_frame_at > self.settings.max_frame_gap:
                # Never finish a partially held gesture after a stalled camera.
                self.require_release()
                self.last_frame_at = now
                self.status = 'Frame gap: show idle'
                return None
        self.last_frame_at = now
        values = list(map(float, probabilities))
        if (len(values) != len(CLASSES) or any(not math.isfinite(p) or p < 0 or p > 1 for p in values)
                or not math.isclose(sum(values), 1.0, abs_tol=1e-4)):
            self.require_release()
            self.status = 'Invalid prediction: show idle'
            return None
        order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
        if values[order[0]] < self.settings.confidence or values[order[0]] - values[order[1]] < self.settings.margin:
            self._clear_candidate()
            self.status = 'Uncertain: hold a clear pose' if self.released else 'Show idle to arm'
            return None
        label = CLASSES[order[0]]
        if label != self.candidate:
            self._clear_candidate()
            self.candidate = label
            self.candidate_since = now
        self.frames += 1
        held = now - self.candidate_since
        if label == 'idle':
            self.progress = min(1.0, self.frames / self.settings.release_frames,
                                held / self.settings.release_seconds)
            if self.frames >= self.settings.release_frames and held >= self.settings.release_seconds:
                self.released = True
            remaining = self.settings.cooldown_seconds - (now - self.last_action_at)
            self.status = ('Hold idle to arm' if not self.released else
                           f'Cooldown: {remaining:.1f}s' if remaining > 0 else 'Ready')
            return None
        if not self.released:
            self._clear_candidate()
            self.status = 'Lower hand: show idle'
            return None
        remaining = self.settings.cooldown_seconds - (now - self.last_action_at)
        if remaining > 0:
            self._clear_candidate()
            self.status = f'Cooldown: {remaining:.1f}s'
            return None
        self.progress = min(1.0, self.frames / self.settings.confirm_frames,
                            held / self.settings.hold_seconds)
        self.status = f'Hold {label}: {min(self.frames, self.settings.confirm_frames)}/{self.settings.confirm_frames}'
        if self.frames >= self.settings.confirm_frames and held >= self.settings.hold_seconds:
            self.last_action_at = now
            self.require_release()
            return label
        return None
