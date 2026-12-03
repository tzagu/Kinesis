"""Draw the report's explanatory diagrams (system, controller, data, model, training, evaluation).

Usage: python -m experiments.build_diagrams [--output docs/report_handoff/diagrams]

Numbers in the diagrams mirror src/config.py, src/control/gestures.py, the frozen
dataset-v4 metadata and the generated tables in docs/report_handoff/tables. Test scores,
training runs and CPU timings are read from those CSVs; the rest are checked constants.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from src.config import CLASSES  # noqa: E402
from src.control.gestures import GestureSettings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, LINE, PAPER = '#17232e', '#52626c', '#7d8c99', '#f4f6f8'
BLUE, AMBER, GREEN, RED = '#246488', '#e5a23e', '#63a58c', '#b5524b'
FILL = {'blue': '#e3eef5', 'amber': '#fbf0df', 'green': '#e5f2ec', 'grey': '#eef1f4',
        'red': '#f6e4e2', 'white': '#ffffff', 'ink': '#173147'}
EDGE = {'blue': BLUE, 'amber': '#c98a2b', 'green': '#3f8a6f', 'grey': '#8a99a6',
        'red': RED, 'white': '#8a99a6', 'ink': '#173147'}

plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none', 'savefig.dpi': 220})


# ---------- drawing helpers (units are inches) ----------

def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis('off')
    return fig, ax


class Box:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    @property
    def left(self):
        return (self.x, self.y + self.h / 2)

    @property
    def right(self):
        return (self.x + self.w, self.y + self.h / 2)

    @property
    def top(self):
        return (self.x + self.w / 2, self.y + self.h)

    @property
    def bottom(self):
        return (self.x + self.w / 2, self.y)

    def at(self, fx, fy):
        return (self.x + fx * self.w, self.y + fy * self.h)


def box(ax, x, y, w, h, title, body='', kind='grey', dashed=False, title_size=10.5, body_size=8.5,
        title_color=INK, body_color=MUTED):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.08',
                                fc=FILL[kind], ec=EDGE[kind], lw=1.3, ls=(0, (4, 3)) if dashed else '-'))
    title_lines = title.count('\n') + 1
    body_lines = body.count('\n') + 1 if body else 0
    title_h = title_lines * title_size * 1.3 / 72
    body_h = body_lines * body_size * 1.4 / 72
    gap = 0.07 if body else 0
    top = y + h / 2 + (title_h + gap + body_h) / 2
    ax.text(x + w / 2, top, title, ha='center', va='top', fontsize=title_size, weight='bold',
            color=title_color, linespacing=1.15)
    if body:
        ax.text(x + w / 2, top - title_h - gap, body, ha='center', va='top', fontsize=body_size,
                color=body_color, linespacing=1.4)
    return Box(x, y, w, h)


def arrow(ax, start, end, color=LINE, rad=0.0, dashed=False, lw=1.5, label=None, label_pos=0.5,
          label_offset=(0, 0), label_size=8, label_color=None, ha='center'):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=13, color=color, lw=lw,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=1, shrinkB=1,
                                 ls=(0, (4, 3)) if dashed else '-', zorder=3))
    if label:
        mx = start[0] + (end[0] - start[0]) * label_pos + label_offset[0]
        my = start[1] + (end[1] - start[1]) * label_pos + label_offset[1]
        tag(ax, mx, my, label, label_size, label_color or MUTED, ha)


def path_arrow(ax, points, color=LINE, dashed=False, lw=1.5):
    """Orthogonal connector: straight segments, arrowhead on the last one."""
    style = (0, (4, 3)) if dashed else '-'
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=lw, ls=style, solid_capstyle='butt', zorder=3)
    arrow(ax, points[-2], points[-1], color=color, dashed=dashed, lw=lw)


def tag(ax, x, y, text, size=8, color=MUTED, ha='center', bg=True):
    ax.text(x, y, text, ha=ha, va='center', fontsize=size, color=color, linespacing=1.3, zorder=4,
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.95) if bg else None)


def lane(ax, x, y, w, h, label, color, ha='left'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12',
                                fc=PAPER, ec='none', zorder=0))
    ax.text(x + 0.2 if ha == 'left' else x + w - 0.2, y + h - 0.2, label, ha=ha, va='center',
            fontsize=9.5, weight='bold', color=color)


def save(fig, out, name):
    for suffix in ('png', 'svg'):
        fig.savefig(out / f'{name}.{suffix}', facecolor='white')
    plt.close(fig)


# ---------- 1. Live system ----------

def system_overview(out):
    s = GestureSettings()
    fig, ax = canvas(15.6, 5.75)
    xs, w, h = [0.5, 3.5, 6.5, 9.5, 12.5], 2.6, 1.45
    lane(ax, 0.25, 3.05, 15.1, 2.45, '1 · PERCEPTION: every camera frame (main loop, CPU)', BLUE)
    lane(ax, 0.25, 0.4, 15.1, 2.3, '2 · ACTION: only confirmed gestures reach the player', '#3f8a6f',
         ha='right')
    r1 = 3.3
    cam = box(ax, xs[0], r1, w, h, 'Webcam (OpenCV)', '640 × 480 BGR frames\n1-frame buffer\nframes never saved')
    pre = box(ax, xs[1], r1, w, h, 'Preprocessing', 'BGR → RGB\nletterbox to 224 × 224\nImageNet mean / std',
              'blue')
    net = box(ax, xs[2], r1, w, h, 'ResNet18', 'fine-tuned v4 checkpoint\n(epoch 16)\n7 logits · 2 CPU threads',
              'blue')
    soft = box(ax, xs[3], r1, w, h, 'Softmax', '7 class probabilities\nidle · play · pause · next\n'
               'previous · mute · unmute', 'blue')
    view = box(ax, xs[4], r1, w, h, 'Preview window', 'mirrored for display only\nclass, confidence,\n'
               'status + hold progress')
    for a, b in ((cam, pre), (pre, net), (net, soft), (soft, view)):
        arrow(ax, a.right, b.left)

    r2 = 0.65
    keys = box(ax, xs[0], r2, w, h, 'Keyboard', 'Space: suspend / resume\nQ or Esc: quit')
    gate = box(ax, xs[1], r2, w, h, 'Gesture gate',
               f'top score ≥ {s.confidence:.2f}, lead ≥ {s.margin:.2f}\n'
               f'hold ≥ {s.confirm_frames} frames and ≥ {s.hold_seconds:.1f} s\n'
               f'idle re-arm · {s.cooldown_seconds:.1f} s cooldown', 'green')
    sess = box(ax, xs[2], r2, w, h, 'Control session',
               'one worker thread\n≤ 1 command in flight\nplayer error → suspend', 'green')
    mpris = box(ax, xs[3], r2, w, h, 'MPRIS client (gdbus)',
                'pinned to one D-Bus owner\nPlay · Pause · Next · Previous\nVolume for mute / unmute', 'green')
    vlc = box(ax, xs[4], r2, w, h, 'VLC media player', 'started with vlc --dbus\nlocal playlist')
    path_arrow(ax, [soft.bottom, (soft.bottom[0], 2.88), (gate.top[0], 2.88), gate.top], color=BLUE)
    tag(ax, (soft.bottom[0] + gate.top[0]) / 2, 2.88, 'probabilities + monotonic timestamp', 8, BLUE)
    arrow(ax, keys.right, gate.left, label='suspend', label_offset=(0, 0.17))
    arrow(ax, gate.right, sess.left, color='#3f8a6f', label='confirmed\ncommand', label_offset=(0, 0.27))
    arrow(ax, sess.right, mpris.left, color='#3f8a6f', label='dispatch', label_offset=(0, 0.17))
    arrow(ax, mpris.right, vlc.left, color='#3f8a6f', label='session\nD-Bus', label_offset=(0, 0.27))
    arrow(ax, sess.at(0.3, 0), gate.at(0.7, 0), color=RED, rad=-0.45, dashed=True)
    tag(ax, (sess.x + gate.x + gate.w) / 2 - 0.05, 0.47, 'error → suspend', 7.5, RED, bg=False)
    ax.text(7.8, 0.13, 'Modes:  preview only (no flags)   ·   --dry-run (gate runs, commands printed)   ·   '
            '--control --player vlc (commands sent)', ha='center', va='center', fontsize=8.5, color=MUTED)
    save(fig, out, 'system-overview')


# ---------- 2. Gesture confirmation state machine ----------

def gesture_state_machine(out):
    s = GestureSettings()
    fig, ax = canvas(13.6, 6.6)
    w, h = 2.7, 1.15
    dis = box(ax, 0.95, 3.5, w, h, 'DISARMED', 'panel: “Show idle to arm”', 'grey', title_size=11.5)
    arm = box(ax, 5.6, 3.5, w, h, 'ARMED', 'panel: “Ready”', 'green', title_size=11.5)
    con = box(ax, 10.25, 3.5, w, h, 'CONFIRMING', 'panel: “Hold next: 2/4”', 'amber', title_size=11.5)
    fire = box(ax, 7.4, 0.5, w, h, 'COMMAND SENT', 'one action per held pose', 'blue', title_size=11.5)
    sus = box(ax, 0.95, 0.5, w, h, 'SUSPENDED', 'panel: “Controls suspended”', 'red', title_size=11.5)

    ax.text(6.8, 6.3, 'A frame is confident when its top probability ≥ '
            f'{s.confidence:.2f} and leads the runner-up by ≥ {s.margin:.2f}.', ha='center', va='center',
            fontsize=9.5, color=INK)
    # start marker
    ax.add_patch(Circle((0.35, dis.left[1]), 0.11, color=INK))
    arrow(ax, (0.46, dis.left[1]), dis.left, color=INK)
    tag(ax, 0.35, dis.left[1] + 0.3, 'start', 8, MUTED, bg=False)

    arrow(ax, dis.at(1, 0.68), arm.at(0, 0.68), color='#3f8a6f',
          label=f'confident idle for\n≥ {s.release_frames} frames and ≥ {s.release_seconds:.2f} s',
          label_offset=(0, 0.42))
    arrow(ax, arm.at(1, 0.68), con.at(0, 0.68), color=AMBER,
          label=f'confident gesture\nand {s.cooldown_seconds:.1f} s cooldown over', label_offset=(0, 0.42))
    arrow(ax, con.at(0, 0.3), arm.at(1, 0.3), color=LINE,
          label='uncertain frame or idle\n(hold progress reset)', label_offset=(0, -0.42))
    arrow(ax, con.bottom, fire.at(0.8, 1), color=BLUE,
          label=f'same label for ≥ {s.confirm_frames} frames\nand ≥ {s.hold_seconds:.1f} s',
          label_offset=(0.95, 0.05))
    arrow(ax, fire.left, dis.at(0.82, 0), color=INK,
          label='idle required again\n(no repeats while held)', label_offset=(-0.25, -0.05))
    arrow(ax, dis.at(0.22, 0), sus.at(0.22, 1), color=RED,
          label='Space key or\nplayer error', label_offset=(-0.05, 0), ha='center')
    arrow(ax, sus.at(0.62, 1), dis.at(0.62, 0), color=LINE,
          label='Space\n(resume)', label_offset=(0.02, 0))

    def loop(b, text):
        x0, y0 = b.at(0.32, 1)
        x1, y1 = b.at(0.68, 1)
        ax.add_patch(FancyArrowPatch((x1, y1), (x0, y0), arrowstyle='-|>', mutation_scale=12, color=LINE,
                                     lw=1.3, connectionstyle='arc3,rad=1.6', shrinkA=1, shrinkB=1))
        tag(ax, b.top[0], b.top[1] + 0.92, text, 8, MUTED)

    loop(dis, 'gesture while disarmed:\n“Lower hand: show idle”')
    loop(arm, f'gesture inside cooldown\nor uncertain: ignored')
    loop(con, 'same label: count frames\nnew label: restart count')

    note = box(ax, 10.65, 0.35, 2.3, 1.55, 'From ANY state',
               f'frame gap > {s.max_frame_gap:.2f} s or\ninvalid output\n→ DISARMED\n\n'
               'Space or player error\n→ SUSPENDED', 'white', title_size=9.5, body_size=8)
    del note
    save(fig, out, 'gesture-state-machine')


# ---------- 3. Data pipeline ----------

def data_pipeline(out):
    fig, ax = canvas(15.0, 6.9)
    xs, w = [0.5, 3.25, 6.0, 8.75], 2.45
    lane(ax, 0.25, 3.65, 11.2, 3.0, 'PUBLIC DATA · HaGRID sample subset', BLUE)
    lane(ax, 0.25, 0.45, 11.2, 3.0, 'CUSTOM DATA · own webcam captures (2 contributors)', '#c98a2b')
    top_y, top_h = 3.9, 2.4
    bot_y, bot_h = 0.7, 2.4
    p1 = box(ax, xs[0], top_y, w, top_h, 'Source images',
             'hagrid-sample-30k-384p\n31,832 images kept\n7,972 participant IDs\n1 conflicting label\nexcluded', 'blue')
    p2 = box(ax, xs[1], top_y, w, top_h, 'Label mapping',
             'like → play\nstop, palm → pause\npeace (+ inverted) → next\none → previous\n'
             'mute → mute · ok → unmute\nall other gestures → idle', 'blue')
    p3 = box(ax, xs[2], top_y, w, top_h, 'Participant split',
             'SHA-256 hash of ID, seed 42\n70 / 15 / 15 target\n5,555 / 1,222 / 1,195 people\n'
             'no person crosses splits', 'blue')
    p4 = box(ax, xs[3], top_y, w, top_h, 'Public splits', 'train 22,328\nval 4,717\ntest 4,787',
             'blue', body_size=9.5)
    c1 = box(ax, xs[0], bot_y, w, bot_h, 'Webcam capture',
             'capture_webcam.py\nmanual + periodic (1.5 s)\n4 sessions, Nov 25–29\nshared ID P001\n'
             '(person not recorded)', 'amber')
    c2 = box(ax, xs[1], bot_y, w, bot_h, 'Curation + audit',
             'blurred / mistaken frames\nremoved by hand: 456\n1,625 images kept\nall 640 × 480', 'amber')
    c3 = box(ax, xs[2], bot_y, w, bot_h, 'Capture grouping',
             'exact pixel duplicates\n+ similar frames ≤ 3 s apart\n(dHash ≤ 6 bits, small\npixel difference)\n'
             '1,525 groups', 'amber')
    c4 = box(ax, xs[3], bot_y, w, bot_h, 'Group split',
             'class / session stratified\n70 / 15 / 15, groups intact\nv3: 521 / 116 / 107\n'
             'v4 adds 618 / 132 / 131\n= 1,139 / 248 / 238', 'amber')
    for row in ((p1, p2, p3, p4), (c1, c2, c3, c4)):
        for a, b in zip(row, row[1:]):
            arrow(ax, a.right, b.left)
    final = box(ax, 12.0, 1.35, 2.65, 4.3, 'Frozen\ndataset-v4',
                'manifest + per-file\nSHA-256 checksums\n\nv3 assignments\nnever move\n\n'
                'train   23,467\nval        4,965\ntest       5,025', 'ink', title_color='white',
                body_color='#dbe6ef', title_size=12, body_size=9.5)
    arrow(ax, p4.right, final.at(0, 0.78), color=BLUE)
    arrow(ax, c4.right, final.at(0, 0.22), color='#c98a2b')
    ax.text(7.5, 0.18, 'Images contain faces: they stay local and out of Git. Only manifests, hashes and '
            'aggregate results are shared.', ha='center', va='center', fontsize=8.5, color=MUTED)
    save(fig, out, 'data-pipeline')


# ---------- 4. ResNet18 transfer learning ----------

def resnet_transfer(out):
    fig, ax = canvas(14.6, 7.2)
    cy = 4.6
    stages = [  # name, shape, height, width, kind
        ('Input', '3×224×224', 3.0, 0.32, 'grey'),
        ('conv1 7×7 /2\n+ BN, ReLU', '64×112×112', 2.5, 0.42, 'blue'),
        ('max-pool\n3×3 /2', '64×56×56', 2.0, 0.42, 'blue'),
        ('layer1\n2 blocks', '64×56×56', 2.0, 0.55, 'blue'),
        ('layer2\n2 blocks', '128×28×28', 1.55, 0.72, 'blue'),
        ('layer3\n2 blocks', '256×14×14', 1.15, 0.9, 'blue'),
        ('layer4\n2 blocks', '512×7×7', 0.8, 1.08, 'blue'),
        ('global\navg-pool', '512', 1.6, 0.22, 'blue'),
    ]
    x, gap, prev = 0.45, 0.42, None
    for name, shape, h, w, kind in stages:
        ax.add_patch(FancyBboxPatch((x, cy - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.04',
                                    fc=FILL[kind], ec=EDGE[kind], lw=1.3))
        ax.text(x + w / 2, cy + h / 2 + 0.12, name, ha='center', va='bottom', fontsize=8.3, color=INK,
                weight='bold', linespacing=1.15)
        ax.text(x + w / 2, cy - h / 2 - 0.12, shape, ha='center', va='top', fontsize=7.8, color=MUTED)
        if prev is not None:
            arrow(ax, (prev, cy), (x, cy), lw=1.2)
        prev = x + w
        x += w + gap
    backbone_end = prev
    # old head (discarded) and new head
    old = box(ax, backbone_end + 0.55, cy + 0.55, 1.75, 0.8, 'FC 512 → 1000',
              'ImageNet classes', 'grey', dashed=True, title_size=9.5, body_size=8)
    ax.plot([old.x + 0.1, old.x + old.w - 0.1], [old.y + 0.1, old.y + old.h - 0.1], color=RED, lw=1.6)
    ax.plot([old.x + 0.1, old.x + old.w - 0.1], [old.y + old.h - 0.1, old.y + 0.1], color=RED, lw=1.6)
    tag(ax, old.top[0], old.top[1] + 0.2, 'removed', 8, RED, bg=False)
    new = box(ax, backbone_end + 0.55, cy - 1.15, 1.75, 0.9, 'FC 512 → 7', 'new gesture head', 'amber',
              title_size=10, body_size=8)
    arrow(ax, (backbone_end, cy), old.left, dashed=True, lw=1.1)
    arrow(ax, (backbone_end, cy), new.left, color='#c98a2b')
    # outputs
    ox = new.right[0] + 0.55
    tag(ax, ox + 0.65, cy + 1.75, 'softmax → class', 8.5, INK, bg=False)
    for i, label in enumerate(CLASSES):
        y = cy + 1.35 - i * 0.42
        ax.add_patch(FancyBboxPatch((ox, y - 0.15), 1.3, 0.3, boxstyle='round,pad=0,rounding_size=0.05',
                                    fc=FILL['amber'], ec=EDGE['amber'], lw=1))
        ax.text(ox + 0.65, y, f'{i} · {label}', ha='center', va='center', fontsize=8.3, color=INK)
        arrow(ax, new.right, (ox, y), color='#d9b47a', lw=0.8)

    def bracket(x0, x1, y, text, color):
        ax.plot([x0, x0, x1, x1], [y + 0.12, y, y, y + 0.12], color=color, lw=1.4)
        ax.text((x0 + x1) / 2, y - 0.16, text, ha='center', va='top', fontsize=9, color=color,
                linespacing=1.35)

    bracket(0.45, backbone_end, 2.6, 'Backbone: ImageNet-1K pretrained weights (IMAGENET1K_V1)\n'
            'all layers fine-tuned, nothing frozen', BLUE)
    bracket(new.x, ox + 1.3, 2.6, 'New head: trained\nfrom scratch', '#c98a2b')
    ax.text(0.45, 0.35, '11,180,103 trainable parameters  ·  ≈ 44.7 MB of float32 weights  ·  '
            'same letterbox + normalisation in training, testing and live use', fontsize=8.8, color=MUTED)

    # residual block inset
    ix, iy = 9.3, 0.8
    ax.text(ix, iy + 0.85, 'Each block (BasicBlock): output = ReLU( F(x) + x )', fontsize=8.5,
            color=INK, weight='bold')
    parts = [('x', 0.25, 'white'), ('3×3 conv\nBN, ReLU', 0.95, 'blue'), ('3×3 conv\nBN', 0.95, 'blue'),
             ('+', 0.32, 'white'), ('ReLU', 0.6, 'blue')]
    px, centers = ix, []
    for label, pw, kind in parts:
        if label in ('x', '+'):
            ax.add_patch(Circle((px + pw / 2, iy), 0.15, fc='white', ec=LINE, lw=1.1))
            ax.text(px + pw / 2, iy, label, ha='center', va='center', fontsize=9, color=INK)
            centers.append((px + pw / 2 - 0.15, px + pw / 2 + 0.15))
        else:
            ax.add_patch(FancyBboxPatch((px, iy - 0.25), pw, 0.5, boxstyle='round,pad=0,rounding_size=0.04',
                                        fc=FILL[kind], ec=EDGE[kind], lw=1))
            ax.text(px + pw / 2, iy, label, ha='center', va='center', fontsize=7.3, color=INK,
                    linespacing=1.1)
            centers.append((px, px + pw))
        px += pw + 0.28
    for (_, a), (b, _) in zip(centers, centers[1:]):
        arrow(ax, (a, iy), (b, iy), lw=1)
    skip_from = (centers[0][0] + 0.15, iy + 0.15)
    skip_to = (centers[3][0] + 0.15, iy + 0.15)
    ax.add_patch(FancyArrowPatch(skip_from, skip_to, arrowstyle='-|>', mutation_scale=11, color=BLUE,
                                 lw=1.1, connectionstyle='arc3,rad=-0.28', shrinkA=0, shrinkB=0))
    tag(ax, (skip_from[0] + skip_to[0]) / 2, iy + 0.5, 'identity shortcut', 7.5, BLUE, bg=False)
    save(fig, out, 'resnet18-transfer')


# ---------- 5. Training procedure and compute ----------

def training_procedure(out):
    fig, ax = canvas(15.4, 7.9)
    # sampling mass chart
    sx, sy, bw, bh = 0.7, 3.95, 0.42, 2.4
    ax.text(sx - 0.1, 7.55, 'Sampling mass (adapted model)', fontsize=10.5, weight='bold', color=INK)
    ax.text(sx - 0.1, 7.22, 'each class 1/7 of draws; within a class 80 % public, 20 % custom',
            fontsize=8.3, color=MUTED)
    for i, label in enumerate(CLASSES):
        x = sx + i * (bw + 0.12)
        ax.add_patch(Rectangle((x, sy), bw, bh * 0.8, fc=BLUE, ec='white', lw=1))
        ax.add_patch(Rectangle((x, sy + bh * 0.8), bw, bh * 0.2, fc=AMBER, ec='white', lw=1))
        ax.text(x + bw / 2, sy - 0.1, label, rotation=40, ha='right', va='top', fontsize=7.8, color=INK,
                rotation_mode='anchor')
    right = sx + 7 * (bw + 0.12) - 0.12
    ax.add_patch(Rectangle((sx, sy + bh + 0.22), 0.18, 0.15, fc=BLUE))
    ax.text(sx + 0.25, sy + bh + 0.295, 'public', va='center', fontsize=8, color=INK)
    ax.add_patch(Rectangle((sx + 1.15, sy + bh + 0.22), 0.18, 0.15, fc=AMBER))
    ax.text(sx + 1.4, sy + bh + 0.295, 'custom', va='center', fontsize=8, color=INK)
    ax.text((sx + right) / 2, 3.2, 'with replacement · 22,328 draws per epoch\nbaseline: same budget, '
            '100 % public', ha='center', va='center', fontsize=8.3, color=MUTED, linespacing=1.4)

    # per-batch loop
    lane(ax, 4.75, 4.05, 6.15, 3.65, 'EVERY BATCH  (32 images · 698 batches / epoch)', BLUE)
    bx, bw2, bh2 = 5.0, 1.8, 1.45
    aug = box(ax, bx, 5.4, bw2, bh2, 'Augment', 'horizontal flip p 0.5\nbrightness and\ncontrast ± 0.15',
              'blue', body_size=8.2)
    fwd = box(ax, bx + 2.05, 5.4, bw2, bh2, 'Forward + loss', 'ResNet18\nmixed precision\ncross-entropy',
              'blue', body_size=8.2)
    upd = box(ax, bx + 4.1, 5.4, bw2, bh2, 'Update', 'AdamW\nlr 1e-4, decay 1e-4\ngradient scaling', 'blue',
              body_size=8.2)
    arrow(ax, aug.right, fwd.left)
    arrow(ax, fwd.right, upd.left)
    path_arrow(ax, [upd.bottom, (upd.bottom[0], 4.6), (aug.bottom[0], 4.6), aug.bottom], color=BLUE)
    tag(ax, (aug.bottom[0] + upd.bottom[0]) / 2, 4.6, 'next batch', 8, BLUE)
    arrow(ax, (right + 0.12, aug.left[1]), aug.left, color=BLUE, label='sampled\nbatch', label_offset=(0, 0.3))

    # per-epoch selection
    lane(ax, 11.15, 1.3, 4.0, 6.4, 'END OF EVERY EPOCH', '#3f8a6f')
    val = box(ax, 11.4, 5.45, 3.5, 1.4, 'Validate', 'public val 4,717 images\ncustom val 248 images\n'
              'macro F1 for each source', 'green', body_size=8.3)
    sel = box(ax, 11.4, 3.85, 3.5, 1.1, 'Selection score', '½ × (public F1 + custom F1)', 'green',
              body_size=8.6)
    dec = box(ax, 11.4, 1.55, 3.5, 1.75, 'Keep best checkpoint',
              'improved → save best.pt\nelse patience + 1\nstop at 5 stale epochs\nor epoch 20', 'green',
              body_size=8.3)
    arrow(ax, (upd.right[0], 6.12), val.left, color='#3f8a6f', label='after\n698 batches',
          label_offset=(0, 0.42))
    arrow(ax, val.bottom, sel.top, color='#3f8a6f')
    arrow(ax, sel.bottom, dec.top, color='#3f8a6f')
    path_arrow(ax, [dec.left, (9.5, dec.left[1]), (9.5, 4.05)], color='#3f8a6f', dashed=True)
    tag(ax, 9.5, 2.95, 'next epoch', 8, '#3f8a6f')
    ax.text(4.95, 3.55, 'Test splits are never seen during training or checkpoint selection.',
            fontsize=8.5, color=INK, style='italic')

    # compute workflow band
    lane(ax, 0.25, 0.2, 10.65, 2.7, 'WHERE IT RAN', INK)
    y, h = 0.45, 1.85
    loc = box(ax, 0.5, y, 2.35, h, 'Laptop', 'data prep, audits\nfrozen manifests\nCPU demo + tests', 'grey',
              body_size=8.2)
    nibi = box(ax, 3.6, y, 3.2, h, 'Nibi cluster (Slurm)',
               'sbatch train.sbatch / train_yolo.sbatch\nH100 MIG slice 1g.10gb\n4 CPUs · 16 GiB · 2 h limit\n'
               'writes under /scratch only', 'blue', body_size=8.2)
    run = box(ax, 7.5, y, 3.15, h, 'Run folder',
              'config.json (data + code hashes)\nhistory.jsonl (each epoch)\nsummary.json · best.pt\n'
              'v4 loop: ResNet 48.8 min · YOLO 51.0 min', 'grey', body_size=8.2)
    arrow(ax, loc.at(1, 0.65), nibi.at(0, 0.65), label='rsync code\n+ data', label_offset=(0, 0.27))
    arrow(ax, nibi.right, run.left)
    arrow(ax, nibi.at(0, 0.3), loc.at(1, 0.3), dashed=True, label='rsync back\nbest.pt + logs',
          label_offset=(0, -0.29))
    save(fig, out, 'training-procedure')


# ---------- 6. Evaluation design ----------

def read_table(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def macro_f1_scores(tables):
    return {(row['model'], row['evaluation_dataset'], row['cohort']): 100 * float(row['macro_f1'])
            for row in read_table(tables / 'test-metrics.csv')}


def evaluation_design(out, tables):
    scores = macro_f1_scores(tables)

    def pair(a, b):
        return scores[a], scores[b]

    fig, ax = canvas(14.2, 6.55)
    col_x, col_w = [3.9, 7.35, 10.8], 3.2
    cohorts = [('Public test', '4,787 images · held-out\nparticipants (never trained on)', BLUE),
               ('Custom test, earlier', '107 images · v3 test split\n(sessions 1–3)', '#c98a2b'),
               ('Custom test, added', '131 images · v4 capture session\n(same session also in training)',
                '#c98a2b')]
    for x, (title, sub, color) in zip(col_x, cohorts):
        ax.add_patch(FancyBboxPatch((x, 5.35), col_w, 0.95, boxstyle='round,pad=0,rounding_size=0.08',
                                    fc='white', ec=color, lw=1.5))
        ax.text(x + col_w / 2, 6.05, title, ha='center', va='center', fontsize=10.5, weight='bold', color=color)
        ax.text(x + col_w / 2, 5.67, sub, ha='center', va='center', fontsize=8, color=MUTED, linespacing=1.3)

    rows = [
        ('A · Does custom data help?', 'ResNet18 v3: public-only\ntraining → adapted training',
         [pair(('resnet18_baseline_v3', 'v3', 'hagrid-test'), ('resnet18_adapted_v3', 'v3', 'hagrid-test')),
          pair(('resnet18_baseline_v3', 'v3', 'custom-test'), ('resnet18_adapted_v3', 'v3', 'custom-test')),
          None]),
        ('B · Do the added captures help?', 'adapted v3 → adapted v4\n(identical v4 cohorts)',
         [pair(('resnet18_adapted_v3', 'v4', 'hagrid-test'), ('resnet18_adapted_v4', 'v4', 'hagrid-test')),
          pair(('resnet18_adapted_v3', 'v4', 'custom-previous-test'),
               ('resnet18_adapted_v4', 'v4', 'custom-previous-test')),
          pair(('resnet18_adapted_v3', 'v4', 'custom-added-test'),
               ('resnet18_adapted_v4', 'v4', 'custom-added-test'))]),
        ('C · Bonus: ResNet18 → YOLO26n-cls', 'final v4 models, same data\nand training recipe',
         [pair(('resnet18_adapted_v4', 'v4', cohort), ('yolo26n_cls_v4', 'v4', cohort))
          for cohort in ('hagrid-test', 'custom-previous-test', 'custom-added-test')]),
    ]
    for r, (title, sub, cells) in enumerate(rows):
        y = 3.95 - r * 1.55
        ax.add_patch(FancyBboxPatch((0.3, y), 3.35, 1.3, boxstyle='round,pad=0,rounding_size=0.08',
                                    fc=PAPER, ec='none'))
        ax.text(0.45, y + 0.95, title, fontsize=10, weight='bold', color=INK, va='center')
        ax.text(0.45, y + 0.42, sub, fontsize=8.2, color=MUTED, va='center', linespacing=1.3)
        for x, cell in zip(col_x, cells):
            if cell is None:
                ax.add_patch(FancyBboxPatch((x, y), col_w, 1.3, boxstyle='round,pad=0,rounding_size=0.08',
                                            fc='white', ec='#dce2e8', lw=1))
                ax.text(x + col_w / 2, y + 0.65, 'not part of v3', ha='center', va='center', fontsize=8.5,
                        color='#9aa7b1')
            else:
                before, after = (round(value, 2) for value in cell)
                delta = after - before  # displayed values, so the card's arithmetic checks out
                color = '#3f8a6f' if delta >= 0 else RED
                ax.add_patch(FancyBboxPatch((x, y), col_w, 1.3, boxstyle='round,pad=0,rounding_size=0.08',
                                            fc=FILL['green'] if delta >= 0 else FILL['red'], ec='none'))
                ax.text(x + col_w / 2, y + 0.82, f'{before:.2f}  →  {after:.2f}', ha='center', va='center',
                        fontsize=13, weight='bold', color=INK)
                ax.text(x + col_w / 2, y + 0.36, f'{delta:+.2f} percentage points', ha='center', va='center',
                        fontsize=8.8, color=color, weight='bold')
    ax.text(0.3, 0.42, 'Cells: test macro F1 (%), first model → second model (YOLO: local CPU evaluation). '
            'One seed per configuration; checkpoints chosen on validation only.', fontsize=8.6, color=INK)
    ax.text(0.3, 0.14, 'Custom test images share recording sessions (and people) with training: '
            'this measures familiar conditions, not unseen users.', fontsize=8.6, color=MUTED)
    save(fig, out, 'evaluation-design')


# ---------- 7. Controlled ResNet18 / YOLO26n-cls comparison ----------

def yolo_comparison(out, tables):
    scores = macro_f1_scores(tables)
    runs = {row['model']: row for row in read_table(tables / 'training-runs.csv')}
    latency = {(row['architecture'], row['scope']): row for row in read_table(tables / 'cpu-latency.csv')}
    res, yolo = runs['resnet18_adapted_v4'], runs['yolo26n_cls_v4']

    fig, ax = canvas(15.0, 6.9)
    shared = box(ax, 0.35, 0.95, 3.9, 5.1, 'Held fixed for both',
                 'frozen dataset-v4 splits\nletterbox 224 × 224, same padding\nsame flips + colour jitter\n'
                 'class-balanced sampler, 20 % custom\nbatch 32 · AdamW lr 1e-4 · seed 42\n'
                 '20 epochs · patience 5\nselection: mean public / custom\nvalidation macro F1\n'
                 'Kinesis training loop\n(not the Ultralytics default recipe)\nNibi H100 MIG 1g.10gb slice',
                 'ink', title_color='white', body_color='#dbe6ef', title_size=11.5, body_size=8.8)
    bx, bw, bh = 5.0, 3.95, 2.25
    rn = box(ax, bx, 3.8, bw, bh, 'ResNet18 (torchvision)',
             f'ImageNet-1K weights · new FC 512 → 7\ninput normalised with ImageNet mean / std\n'
             f'{int(res["parameters"]):,} trainable parameters\n'
             f'job {res["job_id"]} · selected epoch {res["selected_epoch"]}', 'blue', body_size=8.6)
    yo = box(ax, bx, 0.95, bw, bh, 'YOLO26n-cls (Ultralytics 8.4.226)',
             f'ImageNet weights (SHA-256 pinned) · new 7-way head\nclassification only, no boxes\n'
             f'input: RGB in [0, 1], no mean / std\n{int(yolo["parameters"]):,} trainable parameters\n'
             f'job {yolo["job_id"]} · selected epoch {yolo["selected_epoch"]}', 'green', body_size=8.6)
    arrow(ax, shared.at(1, 0.76), rn.left, color=BLUE)
    arrow(ax, shared.at(1, 0.24), yo.left, color='#3f8a6f')
    tag(ax, 4.62, 3.5, 'only the\nnetwork\ndiffers', 8, INK, bg=False)

    def mib(row, key):
        return int(row[key]) / 2 ** 20

    def ms(arch, scope, key='median_ms'):
        return float(latency[(arch, scope)][key])

    metrics = [  # label, ResNet, YOLO, format, higher is better
        ('Public test macro F1 %', scores[('resnet18_adapted_v4', 'v4', 'hagrid-test')],
         scores[('yolo26n_cls_v4', 'v4', 'hagrid-test')], '{:.2f}', True),
        ('Custom test macro F1 %', scores[('resnet18_adapted_v4', 'v4', 'custom-test')],
         scores[('yolo26n_cls_v4', 'v4', 'custom-test')], '{:.2f}', True),
        ('Trainable parameters (M)', int(res['parameters']) / 1e6, int(yolo['parameters']) / 1e6, '{:.2f}', False),
        ('Peak GPU tensor memory (MiB)', mib(res, 'peak_torch_gpu_allocated_bytes'),
         mib(yolo, 'peak_torch_gpu_allocated_bytes'), '{:.0f}', False),
        ('Training loop (min)', float(res['training_loop_seconds']) / 60,
         float(yolo['training_loop_seconds']) / 60, '{:.1f}', False),
        ('CPU latency, median (ms)', ms('resnet18', 'preprocessing_and_inference'),
         ms('yolo26n-cls', 'preprocessing_and_inference'), '{:.1f}', False),
        ('CPU latency, p95 (ms)', ms('resnet18', 'preprocessing_and_inference', 'p95_ms'),
         ms('yolo26n-cls', 'preprocessing_and_inference', 'p95_ms'), '{:.1f}', False),
    ]
    tx, lw_, vw, rh = 9.55, 2.65, 1.1, 0.58
    top = 6.05
    ax.text(tx, top + 0.42, 'Measured result (v4 test, paired local CPU timing)', fontsize=10, weight='bold',
            color=INK, va='center')
    for j, (name, color) in enumerate((('ResNet18', BLUE), ('YOLO26n', '#3f8a6f'))):
        ax.text(tx + lw_ + vw * (j + 0.5), top - rh / 2, name, ha='center', va='center', fontsize=9,
                weight='bold', color=color)
    for i, (label, a, b, fmt, higher) in enumerate(metrics):
        y = top - rh * (i + 1.5)
        if i % 2 == 0:
            ax.add_patch(Rectangle((tx, y - rh / 2), lw_ + 2 * vw, rh, fc=PAPER, ec='none'))
        ax.text(tx + 0.1, y, label, va='center', fontsize=8.6, color=INK)
        best = max(a, b) if higher else min(a, b)
        for j, value in enumerate((a, b)):
            ax.text(tx + lw_ + vw * (j + 0.5), y, fmt.format(value), ha='center', va='center', fontsize=9.5,
                    weight='bold' if value == best else 'normal', color='#3f8a6f' if value == best else MUTED)
    ax.text(tx + 0.1, top - rh * (len(metrics) + 1.15), 'bold green = better of the two', fontsize=7.8,
            color=MUTED, va='center')

    public_gap = round(metrics[0][1], 2) - round(metrics[0][2], 2)
    size_ratio = int(res['parameters']) / int(yolo['parameters'])
    speed_ratio = metrics[5][1] / metrics[5][2]
    ax.text(0.35, 0.45, f'Trade-off: ResNet18 is {public_gap:.2f} points more accurate on public test macro F1; '
            f'YOLO26n-cls is {size_ratio:.1f}× smaller and {speed_ratio:.2f}× faster at the CPU median. '
            'The demo keeps ResNet18.', fontsize=9, color=INK)
    ax.text(0.35, 0.17, 'One seed and one shared recipe; YOLO received no architecture-specific tuning. '
            'CPU timing excludes camera, display and VLC (not live FPS). Training loops ran on separate '
            'allocations.', fontsize=8.3, color=MUTED)
    save(fig, out, 'yolo-comparison-design')


CAPTIONS = [
    ('system-overview', 'Kinesis live system. Every frame is classified on the CPU; only gestures that pass '
     'the confirmation gate are sent to VLC over MPRIS/D-Bus by a single worker thread. The preview is '
     'mirrored for display only; frames are never saved.'),
    ('gesture-state-machine', 'Gesture confirmation controller (src/control/gestures.py). Commands fire once '
     'per held pose, only after a confident idle re-arms the controller and the cooldown has passed.'),
    ('data-pipeline', 'Data preparation for the frozen dataset-v4. Public images are split by participant; '
     'custom images are split by capture group so near-identical frames never cross splits.'),
    ('resnet18-transfer', 'Transfer learning with ResNet18. The ImageNet 1000-class head is replaced by a '
     '7-class head and the whole network is fine-tuned.'),
    ('training-procedure', 'Training procedure: class-balanced sampling with a 20% custom share, per-batch '
     'optimisation, per-epoch checkpoint selection on mean public/custom validation macro F1, and the '
     'laptop/Nibi workflow.'),
    ('evaluation-design', 'Evaluation design and headline test macro F1. Each row compares two models on '
     'identical test cohorts; public and custom results are reported separately. YOLO scores come from the '
     'local CPU evaluation used in RESULTS.'),
    ('yolo-comparison-design', 'Controlled ResNet18 / YOLO26n-cls comparison. Data, preprocessing geometry, '
     'sampler, optimiser, seed, epoch budget and selection rule are shared; only the network and its input '
     'normalisation differ. One seed, no architecture-specific tuning.'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/report_handoff/diagrams')
    parser.add_argument('--tables', type=Path, default=ROOT / 'docs/report_handoff/tables',
                        help='Generated handoff tables (test-metrics, training-runs, cpu-latency)')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    system_overview(args.output)
    gesture_state_machine(args.output)
    data_pipeline(args.output)
    resnet_transfer(args.output)
    training_procedure(args.output)
    evaluation_design(args.output, args.tables)
    yolo_comparison(args.output, args.tables)
    with (args.output / 'captions.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(('diagram', 'caption'))
        writer.writerows(CAPTIONS)
    print(f'Wrote {len(CAPTIONS)} diagrams to {args.output}')


if __name__ == '__main__':
    main()
