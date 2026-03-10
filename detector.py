"""
VisionAI - Object Detection Engine
Wraps YOLOv8 with tracking, heatmap generation, and thread-safe frame access.
"""
import cv2
import numpy as np
import logging
import threading
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Distinct colors for 80 COCO classes (BGR)
np.random.seed(42)
CLASS_COLORS = (np.random.uniform(80, 255, size=(80, 3))).astype(int)


class ObjectDetector:
    def __init__(self, model_path: str):
        self._model = None
        self._model_path = model_path
        self._last_frame = None
        self._frame_lock = threading.Lock()
        self._heatmap = None
        self._heatmap_shape = None
        self._heatmap_lock = threading.Lock()
        self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model(self):
        try:
            self._model = YOLO(self._model_path)
            logger.info(f"Model loaded: {self._model_path}")
        except Exception as exc:
            logger.error(f"Failed to load model: {exc}")
            raise

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_class_names(self) -> list:
        if self._model:
            return list(self._model.names.values())
        return []

    def detect(
        self,
        frame: np.ndarray,
        confidence: float = 0.45,
        classes=None,
        imgsz: int = 640,
        track: bool = True,
    ):
        """
        Run detection/tracking on *frame*.

        Returns
        -------
        detections : list[dict]
            Each dict has keys: id, class, class_id, confidence, bbox [x1,y1,x2,y2]
        annotated_frame : np.ndarray
            Frame with bounding boxes, labels, and overlays drawn.
        """
        if self._model is None:
            return [], frame

        try:
            if track:
                results = self._model.track(
                    frame,
                    conf=confidence,
                    classes=classes,
                    imgsz=imgsz,
                    persist=True,
                    verbose=False,
                )
            else:
                results = self._model.predict(
                    frame,
                    conf=confidence,
                    classes=classes,
                    imgsz=imgsz,
                    verbose=False,
                )

            annotated = frame.copy()
            detections = []

            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cls_name = self._model.names.get(cls_id, str(cls_id))
                    track_id = None
                    if track and box.id is not None:
                        track_id = int(box.id[0])

                    color = tuple(int(c) for c in CLASS_COLORS[cls_id % 80])
                    self._draw_detection(annotated, x1, y1, x2, y2, cls_name, conf, track_id, color)
                    self._update_heatmap(frame.shape[:2], x1, y1, x2, y2)

                    detections.append({
                        'id': track_id,
                        'class': cls_name,
                        'class_id': cls_id,
                        'confidence': round(conf, 3),
                        'bbox': [x1, y1, x2, y2],
                    })

            # Object count badge
            self._draw_badge(annotated, f"Detected: {len(detections)}", (10, 36))

            with self._frame_lock:
                self._last_frame = annotated.copy()

            return detections, annotated

        except Exception as exc:
            logger.error(f"Detection error: {exc}")
            return [], frame

    def get_last_frame(self) -> np.ndarray | None:
        with self._frame_lock:
            return self._last_frame.copy() if self._last_frame is not None else None

    def get_heatmap(self, frame_shape=None) -> np.ndarray | None:
        with self._heatmap_lock:
            if self._heatmap is None:
                return None
            norm = cv2.normalize(self._heatmap, None, 0, 255, cv2.NORM_MINMAX)
            colored = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
            if frame_shape is not None:
                colored = cv2.resize(colored, (frame_shape[1], frame_shape[0]))
            return colored

    def get_heatmap_overlay(self, frame: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        heatmap = self.get_heatmap(frame.shape[:2])
        if heatmap is None:
            return frame
        return cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)

    def reset_heatmap(self):
        with self._heatmap_lock:
            self._heatmap = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _draw_detection(self, frame, x1, y1, x2, y2, cls_name, conf, track_id, color):
        # Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label
        label = f"#{track_id} {cls_name} {conf:.2f}" if track_id is not None else f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)

        # Label background
        label_y = max(y1 - 2, th + 4)
        cv2.rectangle(frame, (x1, label_y - th - 4), (x1 + tw + 4, label_y), color, -1)
        cv2.putText(frame, label, (x1 + 2, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_badge(self, frame, text, pos, bg=(20, 20, 20), fg=(0, 255, 180)):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        x, y = pos
        cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 4, y + 4), bg, -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, fg, 2, cv2.LINE_AA)

    def _update_heatmap(self, shape_hw, x1, y1, x2, y2):
        h, w = shape_hw
        with self._heatmap_lock:
            if self._heatmap is None or self._heatmap.shape != (h, w):
                self._heatmap = np.zeros((h, w), dtype=np.float32)
            y1c, y2c = max(0, y1), min(h, y2)
            x1c, x2c = max(0, x1), min(w, x2)
            if y2c > y1c and x2c > x1c:
                self._heatmap[y1c:y2c, x1c:x2c] += 1
