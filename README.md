# VisionAI — Real-Time Object Detection Dashboard

> **YOLOv8-powered webcam object detection with a beautiful dark web dashboard, live charts, heatmaps, object tracking, and full REST API.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFBB)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-5C3EE8?logo=opencv)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **Real-time detection** | Detects all 80 COCO classes at 15–30 FPS |
| **Object tracking** | Persistent ID assignment across frames (YOLOv8 tracker) |
| **Live charts** | Real-time detection history + class distribution charts |
| **Cumulative heatmap** | Overlay showing where objects appear most |
| **Snapshots** | One-click frame capture with detected objects |
| **CSV export** | Download the full detection log as CSV |
| **Class filter** | Pick any subset of 80 classes to detect |
| **Confidence slider** | Adjust threshold live without restarting |
| **Detection history** | Searchable table of every detection in the session |
| **REST API** | Full JSON API for integration with other systems |
| **Dark neon UI** | Professional dashboard with glassmorphism design |
| **Zero-reload config** | Change confidence, classes, heatmap — all live |

---

## 📸 Dashboard Preview

```
┌────────────────────────────────────────────────────────────────┐
│  👁 VisionAI v2.0  │  Live Feed  │  History  │  Settings  ●   │
├─────────────────────────────────┬──────────────────────────────┤
│                                 │  Detection History  [chart]  │
│        LIVE VIDEO FEED          │                              │
│    [bounding boxes + labels]    │  Top Classes       [donut]   │
│    [FPS counter overlay]        │                              │
├─────────────────────────────────┤──────────────────────────────┤
│  ▶ Start  ■ Stop  📷 Snap  🔥  │                              │
│  Confidence ━━━━━━━━━━━━ 45%   │  Current Detections list     │
├─────────────────────────────────┴──────────────────────────────┤
│  Class Filter (80 COCO classes)                                │
└────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1 — Clone
```bash
git clone https://github.com/YOUR_USERNAME/visionai-object-detection.git
cd visionai-object-detection
```

### 2 — Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3 — Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** PyTorch is pulled in automatically as a dependency of `ultralytics`.
> GPU acceleration (CUDA) is used automatically if available.

### 4 — Add model weights
Place your `model.pt` (YOLOv8 weights) in the project root.
The default `model.pt` is **YOLOv8n** (nano) pre-trained on COCO — no extra download needed if it is already present.

To download the official YOLOv8 nano weights:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
mv yolov8n.pt model.pt
```

### 5 — Run
```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## ⚙️ Configuration

All settings can be changed via **environment variables** (no code editing needed):

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `model.pt` | Path to YOLOv8 weights |
| `CONFIDENCE` | `0.45` | Detection confidence threshold (0–1) |
| `IMAGE_SIZE` | `640` | Inference image size in pixels |
| `ENABLE_TRACKING` | `true` | Enable object tracker (persistent IDs) |
| `CAMERA_INDEX` | `0` | OpenCV camera device index |
| `CAMERA_WIDTH` | `1280` | Camera capture width |
| `CAMERA_HEIGHT` | `720` | Camera capture height |
| `PORT` | `5000` | Web server port |
| `DEBUG` | `false` | Flask debug mode |

**Example:**
```bash
CONFIDENCE=0.6 IMAGE_SIZE=480 python app.py
```

You can also change **confidence, classes, tracking, and heatmap** in real-time
from the **Settings page** or via the REST API — without restarting the server.

---

## 🌐 REST API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/status` | Detection state, FPS, counts, history |
| `POST` | `/api/start` | Start detection |
| `POST` | `/api/stop` | Stop detection |
| `GET` | `/api/config` | Get current runtime config |
| `POST` | `/api/config` | Update runtime config (JSON body) |
| `POST` | `/api/snapshot` | Capture & save current annotated frame |
| `GET` | `/api/heatmap` | Download PNG heatmap image |
| `POST` | `/api/reset_heatmap` | Clear accumulated heatmap |
| `GET` | `/api/export/csv` | Download full detection log as CSV |
| `POST` | `/api/clear_log` | Clear in-memory detection log |

### Get status
```bash
curl http://localhost:5000/api/status
```
```json
{
  "active": true,
  "frame_count": 342,
  "fps": 18.4,
  "total_detections": 1024,
  "class_counts": {"person": 800, "car": 224},
  "detections": [
    {"id": 1, "class": "person", "confidence": 0.91, "bbox": [120, 80, 340, 450]}
  ],
  "history": [{"frame": 340, "count": 3}],
  "uptime": 18.6
}
```

### Update confidence + image size live
```bash
curl -X POST http://localhost:5000/api/config \
     -H "Content-Type: application/json" \
     -d '{"confidence": 0.6, "imgsz": 480, "tracking": true}'
```

### Filter to persons (0) and cars (2) only
```bash
curl -X POST http://localhost:5000/api/config \
     -H "Content-Type: application/json" \
     -d '{"classes": [0, 2]}'
```

> Class IDs follow [COCO labels](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).

---

## 🗂️ Project Structure

```
visionai-object-detection/
├── app.py              # Flask application & MJPEG streaming
├── detector.py         # YOLOv8 detection engine (thread-safe)
├── config.py           # All configuration constants
├── requirements.txt    # Python dependencies
├── model.pt            # YOLOv8 weights (COCO pretrained)
│
├── templates/
│   ├── base.html       # Base layout (navbar, footer, CDN scripts)
│   ├── index.html      # Live detection dashboard + charts
│   ├── history.html    # Detection log table with export
│   └── settings.html   # Runtime settings panel
│
└── static/
    ├── css/style.css   # Dark neon dashboard theme
    ├── js/dashboard.js # Shared JS utilities
    └── snapshots/      # Auto-created for saved frames
```

---

## 🔥 Advanced Usage

### Use a custom YOLOv8 model
```bash
MODEL_PATH=path/to/custom_model.pt python app.py
```

### Train your own model
1. Label your dataset on [Roboflow](https://roboflow.com)
2. Export as YOLOv8 format
3. Fine-tune:
   ```bash
   yolo train data=data.yaml model=yolov8n.pt epochs=100 imgsz=640
   ```
4. Replace `model.pt` with your trained weights

### Enable GPU acceleration (CUDA)
Install PyTorch with CUDA support:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
YOLOv8 will automatically use the GPU — no code changes needed.

### Run headless on a server / Raspberry Pi
```bash
CAMERA_INDEX=0 PORT=8080 python app.py
```
Access the dashboard remotely at `http://<server-ip>:8080`.

### Connect to an IP camera (RTSP)
Edit `config.py`:
```python
CAMERA_INDEX = "rtsp://user:pass@192.168.1.10:554/stream"
```

---

## 🗺️ Roadmap

- [ ] **WebSocket events** — push detection events in real-time to external clients
- [ ] **Zone alerts** — define polygon zones; get notified when objects enter/exit
- [ ] **Video file input** — detect objects in uploaded videos
- [ ] **Multi-camera support** — monitor multiple feeds simultaneously
- [ ] **Email / webhook alerts** — notify when specific classes are detected
- [ ] **Video recording** — save annotated sessions to disk (.mp4)
- [ ] **RTSP / IP camera** — easy connection to network cameras
- [ ] **Docker image** — one-command deploy with `docker compose up`
- [ ] **Authentication** — login-protected dashboard
- [ ] **Mobile-responsive layout** — touch-friendly controls
- [ ] **YOLOv9 / YOLO-World** — plug in next-gen models
- [ ] **Speed estimation** — compute object velocity from consecutive frames
- [ ] **People counting** — entry/exit line crossing counter
- [ ] **Pose estimation** — skeleton overlay using YOLOv8-pose

---

## 🧩 Dependencies

| Package | Purpose |
|---------|---------|
| `flask` | Web server & routing |
| `opencv-python` | Camera capture & image processing |
| `ultralytics` | YOLOv8 model inference & tracking |
| `numpy` | Array operations |
| `chart.js` (CDN) | Real-time charts in browser |
| `font-awesome` (CDN) | UI icons |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/zone-alerts`
3. Commit your changes: `git commit -m "Add zone-based alert system"`
4. Push: `git push origin feature/zone-alerts`
5. Open a Pull Request

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — state-of-the-art object detection
- [Flask](https://flask.palletsprojects.com/) — lightweight Python web framework
- [OpenCV](https://opencv.org/) — computer vision library
- [Chart.js](https://www.chartjs.org/) — beautiful browser-side charts
- [Font Awesome](https://fontawesome.com/) — icon library
- [Roboflow](https://roboflow.com/) — dataset labelling & training platform
