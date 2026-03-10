"""
VisionAI - Configuration
"""
import os


class Config:
    # Flask
    HOST = os.environ.get('HOST', '0.0.0.0')
    PORT = int(os.environ.get('PORT', 5000))
    DEBUG = os.environ.get('DEBUG', 'false').lower() == 'true'
    SECRET_KEY = os.environ.get('SECRET_KEY', 'visionai-2024-secret')

    # Model
    MODEL_PATH = os.environ.get('MODEL_PATH', 'model.pt')

    # Detection defaults (can be changed at runtime via API)
    CONFIDENCE_THRESHOLD = float(os.environ.get('CONFIDENCE', 0.45))
    IMAGE_SIZE = int(os.environ.get('IMAGE_SIZE', 640))
    ENABLE_TRACKING = os.environ.get('ENABLE_TRACKING', 'true').lower() == 'true'
    ACTIVE_CLASSES = None  # None = all 80 COCO classes

    # Camera
    CAMERA_INDEX = int(os.environ.get('CAMERA_INDEX', 0))
    CAMERA_WIDTH = int(os.environ.get('CAMERA_WIDTH', 1280))
    CAMERA_HEIGHT = int(os.environ.get('CAMERA_HEIGHT', 720))
    JPEG_QUALITY = int(os.environ.get('JPEG_QUALITY', 85))

    # Paths
    STATIC_DIR = 'static'
    SNAPSHOTS_DIR = os.path.join(STATIC_DIR, 'snapshots')

    # App metadata
    APP_NAME = 'VisionAI'
    VERSION = '2.0.0'
    DESCRIPTION = 'Real-time AI Object Detection Dashboard'

    # Stats history length (frames)
    HISTORY_LENGTH = 120
    # Max detection log entries stored in memory
    MAX_LOG_ENTRIES = 10000
