import subprocess
import unittest
from concurrent.futures import Future
from threading import Event
from unittest.mock import patch

from src.config import CLASSES
from src.control.gestures import GestureGate, GestureSettings
from src.control.media import GDBus, MediaError, MprisPlayer, PLAYER_INTERFACE, PREFIX
from src.control.session import ControlSession


def probabilities(label, confidence=0.96):
    values = [(1 - confidence) / (len(CLASSES) - 1)] * len(CLASSES)
    values[CLASSES.index(label)] = confidence
    return values


class GestureTests(unittest.TestCase):
    def setUp(self):
        self.gate = GestureGate()
        self.now = 0.0

    def frames(self, label, count, step=0.2, confidence=0.96):
        actions = []
        for _ in range(count):
            action = self.gate.update(probabilities(label, confidence), self.now)
            self.now += step
            if action:
                actions.append(action)
        return actions

    def arm(self):
        self.assertEqual(self.frames('idle', 4), [])
        self.assertTrue(self.gate.released)

    def test_startup_requires_confirmed_idle(self):
        self.assertEqual(self.frames('play', 20), [])
        self.arm()
        self.assertEqual(self.frames('play', 6), ['play'])

    def test_holding_next_never_repeats_or_changes_command(self):
        self.arm()
        self.assertEqual(self.frames('next', 60), ['next'])
        self.assertEqual(self.frames('previous', 20), [])
        self.arm()
        self.assertEqual(self.frames('previous', 6), ['previous'])

    def test_fast_frames_must_also_meet_hold_time(self):
        self.arm()
        self.assertEqual(self.frames('play', 10, step=0.01), [])
        self.assertEqual(self.frames('play', 8, step=0.1), ['play'])

    def test_slow_frames_must_also_meet_frame_count(self):
        self.arm()
        self.assertEqual(self.frames('pause', 2, step=0.65), [])
        self.assertEqual(self.frames('pause', 2, step=0.65), ['pause'])

    def test_alternating_labels_and_low_confidence_reset_confirmation(self):
        self.arm()
        for _ in range(8):
            self.assertEqual(self.frames('play', 2), [])
            self.assertEqual(self.frames('previous', 2), [])
            self.assertEqual(self.frames('previous', 1, confidence=0.70), [])
        self.assertEqual(self.frames('previous', 6), ['previous'])

    def test_margin_rejects_ambiguous_predictions(self):
        self.gate = GestureGate(GestureSettings(confidence=0.4))
        self.arm()
        ambiguous = [0.0] * len(CLASSES)
        ambiguous[1], ambiguous[4] = 0.55, 0.45
        for _ in range(10):
            self.assertIsNone(self.gate.update(ambiguous, self.now))
            self.now += 0.2

    def test_low_confidence_does_not_release_a_held_command(self):
        self.arm()
        self.assertEqual(self.frames('next', 5), ['next'])
        self.assertEqual(self.frames('idle', 20, confidence=0.5), [])
        self.assertEqual(self.frames('next', 20), [])

    def test_cooldown_does_not_accumulate_a_queued_gesture(self):
        self.arm()
        self.frames('next', 5)
        self.arm()
        self.assertEqual(self.frames('next', 3, step=0.1), [])
        self.assertEqual(self.frames('next', 10), ['next'])

    def test_camera_gap_requires_new_idle_release(self):
        self.arm()
        self.frames('mute', 3)
        self.now += 1.0
        self.assertEqual(self.frames('mute', 12), [])
        self.arm()
        self.assertEqual(self.frames('mute', 6), ['mute'])

    def test_invalid_predictions_fail_closed(self):
        for values in ([float('nan')] * 7, [0.0] * 7, [1.0], [-1.0] * 7):
            self.arm()
            self.assertIsNone(self.gate.update(values, self.now))
            self.now += 0.2
            self.assertFalse(self.gate.released)

    def test_suspension_and_resume_require_fresh_idle(self):
        self.arm()
        self.frames('play', 2)
        self.gate.set_enabled(False)
        self.assertEqual(self.frames('play', 20), [])
        self.gate.set_enabled(True)
        self.assertEqual(self.frames('play', 20), [])
        self.arm()
        self.assertEqual(self.frames('play', 6), ['play'])

    def test_invalid_settings_are_rejected(self):
        for kwargs in ({'confidence': float('nan')}, {'hold_seconds': 0}, {'cooldown_seconds': -1},
                       {'confirm_frames': 1}, {'margin': 2}):
            with self.assertRaises(ValueError):
                GestureSettings(**kwargs)


class FakeBus:
    def __init__(self, names=None, volume=0.42, owners=None):
        self.names = [PREFIX + 'vlc'] if names is None else names
        self.owners = owners or {name: f':1.{42 + index}' for index, name in enumerate(self.names)}
        self.volume = volume
        self.calls = []
        self.blocked = set()
        self.on_capability = None

    def call(self, destination, path, method, *args):
        self.calls.append((destination, method, args))
        if method.endswith('.ListNames'):
            return repr((self.names,))
        if method.endswith('.GetNameOwner'):
            return repr((self.owners[args[0]],))
        if method.endswith('.Get'):
            if args[-1] == 'Volume':
                return f'(<{self.volume!r}>,)'
            if self.on_capability:
                self.on_capability()
            return '(<false>,)' if args[-1] in self.blocked else '(<true>,)'
        if method.endswith('.Set'):
            self.volume = float(args[-1][1:-1])
        return '()'

    def stop(self):
        pass

    @property
    def writes(self):
        return [call for call in self.calls if call[1].startswith(PLAYER_INTERFACE + '.') or call[1].endswith('.Set')]


class MediaTests(unittest.TestCase):
    def test_explicit_methods_and_pinned_destination(self):
        bus = FakeBus()
        player = MprisPlayer(bus=bus)
        for action, method in [('play', 'Play'), ('pause', 'Pause'), ('next', 'Next'), ('previous', 'Previous')]:
            player.dispatch(action)
            self.assertEqual(bus.writes[-1], (':1.42', PLAYER_INTERFACE + '.' + method, ()))

    def test_no_player_or_multiple_players_is_an_actionable_error(self):
        for names in ([], [PREFIX + 'vlc.instance1', PREFIX + 'vlc.instance2']):
            with self.assertRaises(MediaError):
                MprisPlayer(bus=FakeBus(names))

    def test_exact_name_can_select_one_of_multiple_vlc_players(self):
        player = MprisPlayer(PREFIX + 'vlc', FakeBus([PREFIX + 'vlc', PREFIX + 'vlc.instance2']))
        self.assertEqual(player.name, PREFIX + 'vlc')

    def test_aliases_of_the_same_vlc_process_are_not_ambiguous(self):
        names = [PREFIX + 'vlc', PREFIX + 'vlc.instance123']
        player = MprisPlayer(bus=FakeBus(names, owners=dict.fromkeys(names, ':1.42')))
        self.assertEqual(player.name, PREFIX + 'vlc')
        self.assertEqual(player.owner, ':1.42')

    def test_missing_capability_sends_no_command(self):
        bus = FakeBus()
        player = MprisPlayer(bus=bus)
        bus.blocked.add('CanGoNext')
        self.assertIn('unavailable', player.dispatch('next'))
        self.assertEqual(bus.writes, [])

    def test_repeated_mute_preserves_volume_and_unmute_restores_it(self):
        bus = FakeBus(volume=0.37)
        player = MprisPlayer(bus=bus)
        player.dispatch('mute')
        player.dispatch('mute')
        self.assertEqual(bus.volume, 0.0)
        player.dispatch('unmute')
        self.assertEqual(bus.volume, 0.37)
        self.assertEqual(len(bus.writes), 2)
        player.dispatch('unmute')
        self.assertEqual(len(bus.writes), 2)

    def test_already_muted_player_does_not_jump_to_an_arbitrary_volume(self):
        bus = FakeBus(volume=0.0)
        player = MprisPlayer(bus=bus)
        self.assertIn('Set volume', player.dispatch('unmute'))
        self.assertEqual(bus.writes, [])

    def test_suspend_during_capability_read_cancels_action(self):
        bus = FakeBus()
        player = MprisPlayer(bus=bus)
        cancelled = Event()
        bus.on_capability = cancelled.set
        self.assertEqual(player.dispatch('next', cancelled), 'Command cancelled')
        self.assertEqual(bus.writes, [])

    def test_invalid_action_is_never_sent(self):
        bus = FakeBus()
        player = MprisPlayer(bus=bus)
        with self.assertRaises(MediaError):
            player.dispatch('idle')
        self.assertEqual(bus.writes, [])

    @patch('src.control.media.subprocess.run')
    def test_timeout_is_reported_without_retry(self, run):
        run.side_effect = subprocess.TimeoutExpired('gdbus', 2)
        with self.assertRaises(MediaError):
            GDBus().call(':1.42', '/path', 'interface.Next')
        run.assert_called_once()


class SessionTests(unittest.TestCase):
    def test_dry_run_all_six_actions_once_per_hold(self):
        session = ControlSession()
        now = 0.0
        actions = []
        try:
            for action in CLASSES[1:]:
                for label, count in [('idle', 5), (action, 20)]:
                    for _ in range(count):
                        result = session.update(probabilities(label), now)
                        if result:
                            actions.append(result)
                        now += 0.2
            self.assertEqual(actions, list(CLASSES[1:]))
        finally:
            session.close()

    def test_inflight_commands_do_not_queue_and_player_error_suspends(self):
        session = ControlSession()
        pending = Future()
        session.pending = pending
        for i in range(20):
            self.assertIsNone(session.update(probabilities('next'), i * 0.2))
        pending.set_exception(MediaError('Disconnected'))
        session.update(probabilities('idle'), 5.0)
        self.assertFalse(session.gate.enabled)
        self.assertIn('Disconnected', session.last_action)
        session.close()

    def test_toggle_cancels_pending_dispatch_and_resets_confirmation(self):
        session = ControlSession()
        session.toggle()
        self.assertTrue(session.cancelled.is_set())
        self.assertFalse(session.gate.enabled)
        session.toggle()
        self.assertFalse(session.gate.released)
        session.close()


if __name__ == '__main__':
    unittest.main()
