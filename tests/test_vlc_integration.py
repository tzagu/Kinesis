"""Opt-in integration test for a PRIVATE dbus-run-session and silent VLC.

Run through dbus-run-session with KINESIS_TEST_PRIVATE_BUS=1. This fixture creates
temporary silent WAVs, routes audio to ALSA's null sink, and closes its own VLC only.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
import wave

from src.config import CLASSES
from src.control.media import MprisPlayer, MediaError, OBJECT_PATH, PLAYER_INTERFACE, PROPERTIES
from src.control.session import ControlSession


@unittest.skipUnless(os.environ.get('KINESIS_TEST_PRIVATE_BUS') == '1', 'requires a private D-Bus session')
class VlcIntegrationTests(unittest.TestCase):
    def test_all_gestures_control_real_vlc_once_per_hold(self):
        with tempfile.TemporaryDirectory(prefix='kinesis-vlc-test-') as directory:
            root = Path(directory)
            tracks = []
            for index in range(3):
                path = root / f'track-{index}.wav'
                with wave.open(str(path), 'wb') as wav:
                    wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
                    wav.writeframes(b'\0\0' * 8000 * 60)
                tracks.append(str(path))
            environment = dict(os.environ, XDG_CONFIG_HOME=str(root / 'config'),
                               XDG_CACHE_HOME=str(root / 'cache'), XDG_DATA_HOME=str(root / 'data'))
            with (root / 'vlc.log').open('w+') as log:
                process = subprocess.Popen(
                    ['/usr/bin/vlc', '--ignore-config', '--no-one-instance', '--intf', 'dummy',
                     '--dbus', '--aout', 'alsa', '--alsa-audio-device', 'null', '--no-video', '--no-media-library',
                     '--no-loop', '--no-repeat', *tracks],
                    env=environment, stdout=log, stderr=log,
                )
                controls = None
                try:
                    deadline = time.monotonic() + 10
                    startup_status = 'Waiting for VLC'
                    while True:
                        try:
                            player = MprisPlayer('vlc')
                            if player.get('CanPause'):
                                break
                            startup_status = 'VLC connected but CanPause is false'
                        except MediaError as error:
                            startup_status = str(error)
                        if process.poll() is not None or time.monotonic() > deadline:
                            log.seek(0)
                            self.fail('Silent VLC did not start: ' + startup_status + '\n' + log.read())
                        time.sleep(0.05)
                    player._set_volume(0.38)
                    self.wait_for(lambda: abs(player.get('Volume') - 0.38) < 0.01)
                    player.dispatch('pause')
                    self.wait_for(lambda: player.get('PlaybackStatus') == 'Paused')
                    original_volume = player.get('Volume')
                    self.assertGreater(original_volume, 0.3)
                    controls = ControlSession(player)
                    now = 0.0

                    def send(action):
                        nonlocal now
                        dispatched = []
                        # A long held pose must still cause exactly one dispatch.
                        for label, count in [('idle', 5), (action, 25)]:
                            values = [0.04 / 6] * len(CLASSES)
                            values[CLASSES.index(label)] = 0.96
                            for _ in range(count):
                                result = controls.update(values, now)
                                now += 0.2
                                if result:
                                    dispatched.append(result)
                                if controls.pending:
                                    controls.pending.result(timeout=5)
                        self.assertEqual(dispatched, [action])
                        self.assertTrue(controls.gate.enabled, controls.last_action)

                    def metadata():
                        return player.bus.call(player.owner, OBJECT_PATH, PROPERTIES + '.Get',
                                               PLAYER_INTERFACE, 'Metadata')

                    send('play')
                    self.wait_for(lambda: player.get('PlaybackStatus') == 'Playing')
                    send('pause')
                    self.wait_for(lambda: player.get('PlaybackStatus') == 'Paused')
                    self.assertIn('track-0.wav', metadata())
                    send('next')
                    self.wait_for(lambda: 'track-1.wav' in metadata())
                    send('previous')
                    self.wait_for(lambda: 'track-0.wav' in metadata())
                    send('mute')
                    self.wait_for(lambda: player.get('Volume') == 0)
                    self.assertGreater(player.saved_volume, 0.3)
                    send('unmute')
                    self.wait_for(lambda: abs(player.get('Volume') - original_volume) < 0.01)
                    self.assertEqual(controls.last_action, 'Restored player volume')
                    print('Silent VLC: play, pause, next, previous, mute, restore-volume verified.')
                finally:
                    if controls:
                        controls.close()
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=3)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 3
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail('VLC did not reach the expected state')
            time.sleep(0.05)


if __name__ == '__main__':
    unittest.main()
