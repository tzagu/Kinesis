# Kinesis: control music with hand gestures

Kinesis uses your webcam to recognize hand gestures and control a local music
playlist in VLC. A small window shows the camera view, the predicted gesture,
and whether a command has been confirmed.

The instructions below run the finished **ResNet18 model** on your CPU. You do
not need a GPU, access to the Nibi cluster, or the training images to try it.

## What you need

- An **Ubuntu desktop** with a webcam and speakers or headphones. The music
  controls use Linux desktop services; Windows and macOS setup is not covered.
- Python 3.12 is recommended. The project was tested with Python 3.12.7.
- At least two local music files, such as MP3 files, to test track changes.
- The project's trained model file, **`best.pt`**, supplied separately by the
  project authors. See step 3 below.
- An internet connection for the initial software installation. Once installed,
  the webcam demo and local music playback work offline.

## 1. Open the project folder

If you already downloaded the project, open its `Kinesis` folder in the file
manager, right-click an empty area, and select **Open in Terminal**.

Alternatively, if you have Git installed and access to the repository:

```bash
git clone https://github.com/tzagu/Kinesis.git
cd Kinesis
```

Run all the Python commands below from this folder, where `requirements.txt`
and the `src` folder are located.

## 2. Install the software once

Install Python's environment tools, VLC, and the desktop connection tool:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip vlc libglib2.0-bin
```

Create a separate Python environment for Kinesis and install its dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/python -m pip install -r requirements.txt
```

The download can take a few minutes. Wait for each command to finish before
running the next one. These commands use the CPU version of PyTorch.

You do not need to activate the environment: using `.venv/bin/python` selects it
directly. The exact package versions from the tested machine are recorded in
[`requirements-cpu.lock.txt`](requirements-cpu.lock.txt).

## 3. Put the trained model in place

**The Git repository does not contain the trained weights.** Obtain the final
ResNet18 `best.pt` file from the project authors or their submission materials.
Use the file from run **`adapted-full-dataset-v4-29061396`**. The YOLO comparison
checkpoint cannot be used with this webcam application.

Create its folder:

```bash
mkdir -p checkpoints/adapted-full-dataset-v4-29061396
```

Copy the supplied `best.pt` into that folder using your file manager. The result
should be:

```text
Kinesis/
  checkpoints/
    adapted-full-dataset-v4-29061396/
      best.pt
```

Only `best.pt` is needed for the demo; the training logs and dataset are optional.
Check that the file is in place:

```bash
ls -lh checkpoints/adapted-full-dataset-v4-29061396/best.pt
```

It should be approximately 128 MiB. If the command says the file does not exist,
check where you copied it before continuing.

## 4. Open VLC and load some music

Close any existing VLC windows. In a separate terminal, start VLC with desktop
control enabled:

```bash
vlc --dbus
```

Leave that terminal and VLC open. Drag at least two music files into VLC's
playlist. Play a track briefly to check the sound, set an audible volume, and
then pause it. Using multiple tracks lets you test **next** and **previous**.

Run VLC and Kinesis under the same desktop user. Run the demo in a local desktop
terminal, not through SSH, and do not launch either application with `sudo`.

## 5. Start Kinesis

Back in the terminal opened in the project folder, run:

```bash
.venv/bin/python -m src.inference.webcam \
  --checkpoint checkpoints/adapted-full-dataset-v4-29061396/best.pt \
  --control --player vlc
```

A webcam window should open after a short startup delay.

1. Face the camera with your hand lowered. Wait until the side panel says **Ready**.
2. Show one of the gestures below and hold it steady until the action is sent.
3. Lower your hand again. Wait for **Ready** before the next gesture.

| Gesture | Action in VLC |
| --- | --- |
| Hand lowered / neutral pose | Prepare for the next command; no music action |
| Thumbs up | Play or resume |
| Open palm | Pause |
| Two raised fingers / peace sign | Next track |
| One raised index finger | Previous track |
| Finger to lips | Mute |
| OK sign | Restore the volume saved when Kinesis muted VLC |

Use good lighting and keep your whole hand in view, with space between your hand
and body. The model can confuse similar poses; watch the predicted label and
adjust your pose if needed.

**Click the Kinesis window before using keyboard controls:**

- **Space:** suspend or resume gesture control. After resuming, lower your hand
  until the panel says **Ready**.
- **Q** or **Esc:** close Kinesis and release the webcam. VLC stays open.

The app requires at least **80% confidence**, a **20 percentage point lead** over
the next prediction, and at least **four consecutive qualifying frames spanning
0.6 seconds** before sending a command. It sends only one command per held
gesture, requires a return to idle, and waits at least **1.5 seconds** between
actions. A high confidence score does not guarantee that a gesture is correct.

Kinesis does not save webcam images or video.

## Try recognition without controlling music

VLC is not needed for this mode. It still shows gesture confirmation, but sends
no music commands:

```bash
.venv/bin/python -m src.inference.webcam \
  --checkpoint checkpoints/adapted-full-dataset-v4-29061396/best.pt \
  --dry-run
```

For a simple prediction preview without the confirmation panel, omit `--dry-run`.

## Common problems

| Problem | What to try |
| --- | --- |
| `No module named src` or `.venv/bin/python` is missing | Open a terminal in the project folder. Complete step 2 if you have not created the environment yet. Use the commands exactly as shown, including `-m`. |
| The checkpoint file is missing | Complete step 3. Downloading or cloning the code does not download `best.pt`. |
| The camera will not open | Close other apps using the webcam and check its privacy switch or permissions. Try adding `--camera 1` to the launch command if you have another camera. |
| No VLC player is found | Start VLC with `vlc --dbus` and load a playlist. Keep VLC and Kinesis in the same desktop session. Use the player check below. |
| More than one VLC player is found | Close the extra VLC instances, then restart Kinesis. |
| The label looks right but no command is sent | Lower your hand until **Ready**, then hold the gesture steadily. A label alone is not enough: confidence and hold time must also pass. |
| Next or previous does nothing | Check that VLC has more than one track and that a track is available in that direction. |
| Unmute does nothing | Set the volume in VLC manually once, then try Kinesis's mute followed by unmute. Kinesis restores the volume it saved itself. |
| Controls are suspended after a player error | Make sure VLC is still running. If you closed or restarted VLC, restart Kinesis so it can reconnect. |
| No webcam window appears in a remote terminal | Run the application on the Ubuntu desktop with the webcam attached. The demo needs a graphical session. |

To check whether VLC is visible to Kinesis:

```bash
.venv/bin/python -m src.inference.webcam --list-players
```

With VLC running, this should print a name such as `org.mpris.MediaPlayer2.vlc`.
To see all available command options:

```bash
.venv/bin/python -m src.inference.webcam --help
```

## Run it again later

You only need to install dependencies and copy the checkpoint once. For later
sessions, open VLC and load music as in step 4, then run the command in step 5
from the project folder.

## For the professor or reviewer

- **Results and figures:** open [`docs/report_handoff/index.html`](docs/report_handoff/index.html)
  in a web browser, or read [`RESULTS.md`](docs/report_handoff/RESULTS.md).
- **Dataset, training, and evaluation methods:** see
  [`METHODS.md`](docs/report_handoff/METHODS.md).
- **Further project commands and source layout:** see
  [`docs/workflow.md`](docs/workflow.md).
- **References and AI assistance acknowledgment:** see
  [`REFERENCES.md`](docs/report_handoff/REFERENCES.md).

The live application uses ResNet18. YOLO26n-cls was evaluated separately for the
report's model comparison and is not required to run the music demo. The original
images and trained weights are excluded from Git; no private image dataset is
needed to review the saved results or run the demo with the supplied checkpoint.
