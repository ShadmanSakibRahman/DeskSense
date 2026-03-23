# DeskSense - Real-Time AI Workspace Monitor

A real-time computer vision system that monitors workspace behavior using YOLOv8 object detection. DeskSense tracks user presence, phone distractions, and hydration patterns through live video feeds, providing intelligent alerts to help maintain focus and well-being during work sessions.

## Demo

https://github.com/user-attachments/assets/demo-desksense.mp4

> See `demo/` folder for the recorded demo video.

## Features

- **Multi-State Detection Engine** - Tracks four workspace states in real-time:
  - **Deep Work** (Green) - User is present and focused
  - **Distracted** (Red) - Phone detected for extended duration
  - **Dehydrated** (Blue) - No drink detected within threshold
  - **Empty Desk** (Yellow) - User away, timers paused

- **YOLOv8 Object Detection** - Detects persons, phones, cups, and bottles with configurable confidence thresholds

- **Custom HUD Overlay** - Semi-transparent heads-up display with real-time state information, detection status, and timer tracking

- **Adaptive Bounding Boxes** - Color-coded bounding boxes that change based on current workspace state

- **Context-Aware Alerts** - Flashing on-screen warnings for phone distraction and hydration reminders with duration tracking

- **Configurable via CLI** - Model weights, confidence threshold, and video source all adjustable from command line

## How It Works

```
Camera Feed --> YOLOv8 Detection --> State Engine --> HUD + Alerts
                     |                    |
              Person/Phone/Cup     Deep Work / Distracted /
              detection            Dehydrated / Empty Desk
```

The system runs YOLOv8 inference on each frame, tracks detection events over time with configurable thresholds, and renders a real-time HUD overlay with state-dependent visualizations and alerts.

## Installation

```bash
# Clone the repository
git clone https://github.com/ShadmanSakibRahman/DeskSense.git
cd DeskSense

# Install dependencies
pip install -r requirements.txt
```

YOLOv8 weights (`yolov8n.pt`) are downloaded automatically on first run.

## Usage

```bash
# Run with default webcam
python desksense.py

# Run with specific camera index
python desksense.py --source 1

# Run on a video file
python desksense.py --source path/to/video.mp4

# Custom model and confidence
python desksense.py --model yolov8s.pt --conf 0.5
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--source` | `0` | Camera index or path to video file |
| `--model` | `yolov8n.pt` | YOLO model weights |
| `--conf` | `0.4` | Detection confidence threshold |

### Controls

- Press `q` to quit

## Configuration

Detection thresholds can be adjusted at the top of `desksense.py`:

```python
PERSON_AWAY_THRESHOLD = 5          # Seconds before marking desk as empty
PHONE_DISTRACTION_THRESHOLD = 2    # Seconds of phone detection before warning
HYDRATION_REMINDER_THRESHOLD = 30  # Seconds without drink before alert
```

## Tech Stack

- **Python 3.10+**
- **YOLOv8** (Ultralytics) - Real-time object detection
- **OpenCV** - Video capture, frame processing, and HUD rendering
- **NumPy** - Numerical operations

## Requirements

- Python 3.10 or higher
- Webcam or video file
- GPU recommended for real-time performance (CPU works but slower)

## License

MIT License - see [LICENSE](LICENSE) for details.
