"""Простая детекция лиц через OpenCV Haar Cascade.
Без идентификации — только «есть лицо / нет лица».
"""
import cv2
import logging

logger = logging.getLogger(__name__)

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _cascade = cv2.CascadeClassifier(path)
        if _cascade.empty():
            raise RuntimeError("Failed to load Haar cascade")
        logger.info("Haar cascade loaded")
    return _cascade


def detect_faces(frame_bgr):
    """Возвращает список прямоугольников [x, y, w, h] для найденных лиц."""
    cascade = _get_cascade()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )
    return faces.tolist() if len(faces) else []
