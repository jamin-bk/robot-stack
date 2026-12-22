"""Идентификация лиц через InsightFace + FAISS-подобный поиск по косинусу."""
import os
import logging
import pickle
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

FACES_DIR = "/app/faces"
CACHE_FILE = "/tmp/faces.pkl"

_face_app = None
_known_embeddings = None
_known_names = None


def _get_app():
    global _face_app
    if _face_app is None:
        from insightface.app import FaceAnalysis
        logger.info("Loading InsightFace (buffalo_l)...")
        _face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        _face_app.prepare(ctx_id=0, det_size=(640, 640))
        logger.info("InsightFace loaded")
    return _face_app


def _load_known():
    global _known_embeddings, _known_names
    if _known_embeddings is not None:
        return

    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as f:
                data = pickle.load(f)
            _known_embeddings = data["embeddings"]
            _known_names = data["names"]
            logger.info(f"Loaded {len(_known_names)} faces from cache")
            return
        except Exception as e:
            logger.warning(f"cache load failed: {e}")

    if not os.path.isdir(FACES_DIR):
        _known_embeddings = np.zeros((0, 512), dtype=np.float32)
        _known_names = []
        return

    import cv2
    app = _get_app()
    embs, names = [], []

    for fname in sorted(os.listdir(FACES_DIR)):
        path = os.path.join(FACES_DIR, fname)
        if not os.path.isfile(path):
            continue
        img = cv2.imread(path)
        if img is None:
            logger.warning(f"cannot read {path}")
            continue
        faces = app.get(img)
        if not faces:
            logger.warning(f"no face in {fname}")
            continue
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        embs.append(face.normed_embedding.astype(np.float32))
        names.append(Path(fname).stem)
        logger.info(f"indexed {names[-1]} from {fname}")

    _known_embeddings = np.vstack(embs) if embs else np.zeros((0, 512), dtype=np.float32)
    _known_names = names

    try:
        with open(CACHE_FILE, "wb") as f:
            pickle.dump({"embeddings": _known_embeddings, "names": _known_names}, f)
    except Exception as e:
        logger.warning(f"cache save failed: {e}")


def recognize(frame_bgr, threshold: float = 0.42):
    """Возвращает список: [{"name": "vincent", "score": 0.68, "bbox": [...]}, ...]"""
    _load_known()
    if _known_embeddings is None or len(_known_names) == 0:
        return []

    app = _get_app()
    faces = app.get(frame_bgr)
    results = []

    for f in faces:
        emb = f.normed_embedding.astype(np.float32)
        sims = _known_embeddings @ emb
        idx = int(np.argmax(sims))
        score = float(sims[idx])
        name = _known_names[idx] if score >= threshold else "unknown"
        results.append({
            "name": name,
            "score": score,
            "bbox": [int(x) for x in f.bbox],
        })

    return results


def reload():
    global _known_embeddings, _known_names
    if os.path.exists(CACHE_FILE):
        os.remove(CACHE_FILE)
    _known_embeddings = None
    _known_names = None