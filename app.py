"""
VisionAI - Real-time Object Detection Dashboard
Main Flask application
"""
import os
import io
import cv2
import csv
import time
import logging
import threading
from collections import defaultdict, deque
from datetime import datetime

from flask import (
    Flask, Response, render_template, jsonify,
    request, send_file, stream_with_context
)

from config import Config
from detector import ObjectDetector

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(name)s  %(message)s',
)
logger = logging.getLogger('visionai')

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = Config.SECRET_KEY

# ---------------------------------------------------------------------------
# Shared state (protected by state_lock)
# ---------------------------------------------------------------------------
state_lock = threading.Lock()
detection_state = {
    'active': False,
    'frame_count': 0,
    'fps': 0.0,
    'detections': [],          # detections in latest frame
    'history': deque(maxlen=Config.HISTORY_LENGTH),  # {frame, count, ts}
    'start_time': None,
    'total_detections': 0,
    'class_counts': defaultdict(int),
}

# Detection log (all individual detections for CSV export)
log_lock = threading.Lock()
detection_log = deque(maxlen=Config.MAX_LOG_ENTRIES)

# Runtime config (mutable via API)
runtime_cfg = {
    'confidence': Config.CONFIDENCE_THRESHOLD,
    'classes': Config.ACTIVE_CLASSES,
    'imgsz': Config.IMAGE_SIZE,
    'tracking': Config.ENABLE_TRACKING,
    'show_heatmap': False,
}

# Lazy-initialised detector
_detector = None
_detector_lock = threading.Lock()


def get_detector() -> ObjectDetector:
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = ObjectDetector(Config.MODEL_PATH)
    return _detector


# ---------------------------------------------------------------------------
# Frame generator (runs inside the streaming response thread)
# ---------------------------------------------------------------------------
def generate_frames():
    det = get_detector()
    cap = cv2.VideoCapture(Config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)

    if not cap.isOpened():
        logger.error("Cannot open camera %d", Config.CAMERA_INDEX)
        return

    logger.info("Camera %d opened", Config.CAMERA_INDEX)
    frame_times: deque = deque(maxlen=30)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                logger.warning("Frame read failed – retrying")
                time.sleep(0.05)
                continue

            now = time.time()
            frame_times.append(now)
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0

            with state_lock:
                is_active = detection_state['active']
                cfg_snap = dict(runtime_cfg)

            if is_active:
                detections, annotated = det.detect(
                    frame,
                    confidence=cfg_snap['confidence'],
                    classes=cfg_snap['classes'],
                    imgsz=cfg_snap['imgsz'],
                    track=cfg_snap['tracking'],
                )

                if cfg_snap['show_heatmap']:
                    annotated = det.get_heatmap_overlay(annotated, alpha=0.4)

                # FPS badge
                h, w = annotated.shape[:2]
                cv2.putText(annotated, f"FPS {fps:.1f}", (w - 130, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 180), 2, cv2.LINE_AA)

                with state_lock:
                    detection_state['frame_count'] += 1
                    detection_state['fps'] = fps
                    detection_state['detections'] = detections
                    detection_state['total_detections'] += len(detections)
                    for d in detections:
                        detection_state['class_counts'][d['class']] += 1
                    detection_state['history'].append({
                        'frame': detection_state['frame_count'],
                        'count': len(detections),
                        'ts': now,
                    })

                with log_lock:
                    ts = datetime.now().isoformat(timespec='milliseconds')
                    for d in detections:
                        detection_log.append({
                            'timestamp': ts,
                            'frame': detection_state['frame_count'],
                            'class': d['class'],
                            'confidence': d['confidence'],
                            'track_id': d['id'],
                            'x1': d['bbox'][0], 'y1': d['bbox'][1],
                            'x2': d['bbox'][2], 'y2': d['bbox'][3],
                        })

                output_frame = annotated
            else:
                paused = frame.copy()
                cv2.putText(paused, "PAUSED  —  press Start to begin",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 165, 255), 2, cv2.LINE_AA)
                h, w = paused.shape[:2]
                cv2.putText(paused, f"FPS {fps:.1f}", (w - 130, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 100, 100), 2, cv2.LINE_AA)
                output_frame = paused

            ok2, buf = cv2.imencode(
                '.jpg', output_frame,
                [cv2.IMWRITE_JPEG_QUALITY, Config.JPEG_QUALITY]
            )
            if not ok2:
                continue

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + buf.tobytes()
                + b'\r\n'
            )

    except GeneratorExit:
        pass
    except Exception as exc:
        logger.error("generate_frames error: %s", exc, exc_info=True)
    finally:
        cap.release()
        logger.info("Camera released")


# ---------------------------------------------------------------------------
# Routes – pages
# ---------------------------------------------------------------------------
@app.route('/')
def index():
    det = get_detector()
    return render_template(
        'index.html',
        class_names=det.get_class_names(),
        config=Config,
    )


@app.route('/history')
def history():
    with log_lock:
        logs = list(detection_log)
    return render_template('history.html', logs=logs, config=Config)


@app.route('/settings')
def settings():
    return render_template('settings.html', config=Config, runtime=runtime_cfg)


# ---------------------------------------------------------------------------
# Routes – video stream
# ---------------------------------------------------------------------------
@app.route('/video_feed')
def video_feed():
    return Response(
        stream_with_context(generate_frames()),
        mimetype='multipart/x-mixed-replace; boundary=frame',
    )


# ---------------------------------------------------------------------------
# Routes – REST API
# ---------------------------------------------------------------------------
@app.route('/api/status')
def api_status():
    with state_lock:
        hist = [
            {'frame': h['frame'], 'count': h['count']}
            for h in detection_state['history']
        ]
        return jsonify({
            'active': detection_state['active'],
            'frame_count': detection_state['frame_count'],
            'fps': round(detection_state['fps'], 1),
            'total_detections': detection_state['total_detections'],
            'class_counts': dict(detection_state['class_counts']),
            'detections': detection_state['detections'],
            'history': hist,
            'uptime': (
                (datetime.now() - detection_state['start_time']).total_seconds()
                if detection_state['start_time'] else 0
            ),
        })


@app.route('/api/start', methods=['POST'])
def api_start():
    with state_lock:
        detection_state['active'] = True
        detection_state['start_time'] = datetime.now()
        detection_state['frame_count'] = 0
        detection_state['total_detections'] = 0
        detection_state['class_counts'] = defaultdict(int)
        detection_state['history'].clear()
        detection_state['detections'] = []
    get_detector().reset_heatmap()
    logger.info("Detection started")
    return jsonify({'status': 'started'})


@app.route('/api/stop', methods=['POST'])
def api_stop():
    with state_lock:
        detection_state['active'] = False
    logger.info("Detection stopped")
    return jsonify({'status': 'stopped'})


@app.route('/api/config', methods=['GET', 'POST'])
def api_config():
    global runtime_cfg
    if request.method == 'POST':
        data = request.get_json(force=True) or {}
        with state_lock:
            if 'confidence' in data:
                runtime_cfg['confidence'] = max(0.01, min(1.0, float(data['confidence'])))
            if 'classes' in data:
                runtime_cfg['classes'] = data['classes'] or None
            if 'imgsz' in data:
                runtime_cfg['imgsz'] = int(data['imgsz'])
            if 'tracking' in data:
                runtime_cfg['tracking'] = bool(data['tracking'])
            if 'show_heatmap' in data:
                runtime_cfg['show_heatmap'] = bool(data['show_heatmap'])
        return jsonify({'status': 'updated', 'config': runtime_cfg})
    with state_lock:
        return jsonify(runtime_cfg)


@app.route('/api/snapshot', methods=['POST'])
def api_snapshot():
    det = get_detector()
    frame = det.get_last_frame()
    if frame is None:
        return jsonify({'error': 'No frame available yet'}), 400

    os.makedirs(Config.SNAPSHOTS_DIR, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:21]
    filename = f'snapshot_{ts}.jpg'
    filepath = os.path.join(Config.SNAPSHOTS_DIR, filename)
    cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    logger.info("Snapshot saved: %s", filepath)
    return jsonify({'status': 'saved', 'filename': filename, 'url': f'/snapshots/{filename}'})


@app.route('/api/heatmap')
def api_heatmap():
    det = get_detector()
    heatmap = det.get_heatmap()
    if heatmap is None:
        return jsonify({'error': 'No heatmap data yet – start detection first'}), 404
    _, buf = cv2.imencode('.png', heatmap)
    return Response(buf.tobytes(), mimetype='image/png')


@app.route('/api/reset_heatmap', methods=['POST'])
def api_reset_heatmap():
    get_detector().reset_heatmap()
    return jsonify({'status': 'heatmap reset'})


@app.route('/api/export/csv')
def api_export_csv():
    with log_lock:
        logs = list(detection_log)

    fields = ['timestamp', 'frame', 'class', 'confidence', 'track_id', 'x1', 'y1', 'x2', 'y2']
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(logs)
    output.seek(0)

    filename = f'visionai_detections_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=filename,
    )


@app.route('/api/clear_log', methods=['POST'])
def api_clear_log():
    with log_lock:
        detection_log.clear()
    return jsonify({'status': 'log cleared'})


@app.route('/snapshots/<path:filename>')
def serve_snapshot(filename):
    return send_file(os.path.join(Config.SNAPSHOTS_DIR, filename), mimetype='image/jpeg')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    os.makedirs(Config.SNAPSHOTS_DIR, exist_ok=True)
    logger.info("=" * 60)
    logger.info("  %s v%s", Config.APP_NAME, Config.VERSION)
    logger.info("  %s", Config.DESCRIPTION)
    logger.info("  http://%s:%d", Config.HOST, Config.PORT)
    logger.info("=" * 60)

    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
        threaded=True,
    )
