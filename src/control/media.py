"""Control one pinned MPRIS player using Ubuntu's gdbus command.

Protocol: https://specifications.freedesktop.org/mpris/latest/Player_Interface.html
Commands are argument arrays, never shell strings. The desktop bus is used only
when explicitly connecting a player; importing this module has no side effects.
"""

import ast
import math
import shutil
import subprocess
from pathlib import Path
from threading import Event

PREFIX = 'org.mpris.MediaPlayer2.'
PLAYER_INTERFACE = 'org.mpris.MediaPlayer2.Player'
OBJECT_PATH = '/org/mpris/MediaPlayer2'
PROPERTIES = 'org.freedesktop.DBus.Properties'


class MediaError(RuntimeError):
    pass


class GDBus:
    def __init__(self):
        self.executable = '/usr/bin/gdbus' if Path('/usr/bin/gdbus').is_file() else shutil.which('gdbus')
        if not self.executable:
            raise MediaError('gdbus is missing; install Ubuntu package libglib2.0-bin.')
        self.cancelled = Event()

    def call(self, destination, path, method, *arguments):
        if self.cancelled.is_set():
            raise MediaError('Media control stopped.')
        try:
            result = subprocess.run(
                [self.executable, 'call', '--session', '--timeout', '1', '--dest', destination,
                 '--object-path', path, '--method', method, *arguments],
                text=True, capture_output=True, timeout=2, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise MediaError(f'Player did not respond: {error}') from error
        if result.returncode:
            raise MediaError(result.stderr.strip() or 'Player command failed.')
        return result.stdout.strip()

    def stop(self):
        self.cancelled.set()


def _literal(reply):
    try:
        return ast.literal_eval(reply)
    except (ValueError, SyntaxError) as error:
        raise MediaError(f'Unexpected player reply: {reply[:120]}') from error


def list_players(bus=None):
    bus = bus or GDBus()
    reply = bus.call('org.freedesktop.DBus', '/org/freedesktop/DBus', 'org.freedesktop.DBus.ListNames')
    return sorted(name for name in _literal(reply)[0] if name.startswith(PREFIX))


class MprisPlayer:
    def __init__(self, selector='vlc', bus=None):
        self.bus = bus or GDBus()
        name = selector if selector.startswith(PREFIX) else PREFIX + selector
        available = list_players(self.bus)
        matches = [candidate for candidate in available
                   if candidate == name or candidate.startswith(name + '.')]
        if selector.startswith(PREFIX) and selector in available:
            matches = [selector]
        if not matches:
            raise MediaError(f'No {selector} player found. Start VLC with vlc --dbus and load a music playlist first.')
        owners = {candidate: _literal(self.bus.call('org.freedesktop.DBus', '/org/freedesktop/DBus',
                                                   'org.freedesktop.DBus.GetNameOwner', candidate))[0]
                  for candidate in matches}
        # VLC can publish both vlc and vlc.instancePID for the same connection.
        if len(set(owners.values())) > 1:
            raise MediaError('Multiple players match; use --player with one exact name: ' + ', '.join(matches))
        self.name = name if name in owners else matches[0]
        # Pin the unique connection: never switch to another app or restarted VLC.
        self.owner = owners[self.name]
        self.saved_volume = None
        if self.get('CanControl') is not True:
            raise MediaError('This player does not permit media controls.')

    def get(self, name):
        reply = self.bus.call(self.owner, OBJECT_PATH, PROPERTIES + '.Get', PLAYER_INTERFACE, name)
        if not reply.startswith('(<') or not reply.endswith('>,)'):
            raise MediaError(f'Unexpected property reply: {reply[:120]}')
        value = reply[2:-3]
        if value in ('true', 'false'):
            return value == 'true'
        return _literal(value)

    def _set_volume(self, volume, cancelled=None):
        if cancelled is not None and cancelled.is_set():
            return False
        self.bus.call(self.owner, OBJECT_PATH, PROPERTIES + '.Set', PLAYER_INTERFACE, 'Volume',
                      f'<{float(volume)!r}>')
        return True

    def dispatch(self, action, cancelled=None):
        commands = {'play': ('Play', 'CanPlay'), 'pause': ('Pause', 'CanPause'),
                    'next': ('Next', 'CanGoNext'), 'previous': ('Previous', 'CanGoPrevious')}
        if action not in (*commands, 'mute', 'unmute'):
            raise MediaError(f'Unsupported media action: {action}')
        if cancelled is not None and cancelled.is_set():
            return 'Command cancelled'
        if action in commands:
            method, capability = commands[action]
            if self.get(capability) is not True:
                return f'{action}: unavailable in this playlist'
            if cancelled is not None and cancelled.is_set():
                return 'Command cancelled'
            self.bus.call(self.owner, OBJECT_PATH, PLAYER_INTERFACE + '.' + method)
            return f'Sent: {action}'
        volume = self.get('Volume')
        if isinstance(volume, bool) or not isinstance(volume, (int, float)) or not math.isfinite(volume) or volume < 0:
            raise MediaError('Player returned an invalid volume.')
        if action == 'mute':
            if volume > 0:
                self.saved_volume = volume
                if not self._set_volume(0, cancelled):
                    return 'Command cancelled'
            return 'Muted VLC' if self.name.startswith(PREFIX + 'vlc') else 'Muted player'
        if volume > 0:
            return 'Already unmuted'
        if self.saved_volume is None:
            return 'Set volume in VLC once, then retry'
        if not self._set_volume(self.saved_volume, cancelled):
            return 'Command cancelled'
        return 'Restored player volume'

    def stop(self):
        self.bus.stop()
