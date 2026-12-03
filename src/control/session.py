"""Keep media I/O off the camera loop, with at most one command in flight."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

from src.control.gestures import GestureGate
from src.control.media import MediaError


class ControlSession:
    def __init__(self, player=None, settings=None):
        self.player = player
        self.gate = GestureGate(settings)
        self.executor = ThreadPoolExecutor(max_workers=1) if player else None
        self.pending = None
        self.last_action = 'No action yet'
        self.closed = False
        self.cancelled = Event()

    def update(self, probabilities, now):
        if self.closed:
            return None
        if self.pending is not None:
            if not self.pending.done():
                return None
            try:
                self.last_action = self.pending.result()
            except MediaError as error:
                self.gate.set_enabled(False)
                self.last_action = f'Player error: {error}'
            self.pending = None
            if self.gate.enabled:
                self.gate.require_release()
            print(self.last_action, flush=True)
        action = self.gate.update(probabilities, now)
        if action:
            if self.player:
                self.last_action = f'Sending: {action}'
                self.cancelled = Event()
                self.pending = self.executor.submit(self.player.dispatch, action, self.cancelled)
            else:
                self.last_action = f'Dry run: {action}'
                print(self.last_action, flush=True)
        return action

    @property
    def status(self):
        if not self.gate.enabled:
            return self.gate.status
        return 'Sending command...' if self.pending else self.gate.status

    def toggle(self):
        self.gate.set_enabled(not self.gate.enabled)
        if not self.gate.enabled:
            self.cancelled.set()

    def close(self):
        self.closed = True
        self.gate.set_enabled(False)
        self.cancelled.set()
        if self.player:
            self.player.stop()
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
