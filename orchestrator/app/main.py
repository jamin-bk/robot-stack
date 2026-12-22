import os
import asyncio
import json
import time
import logging
from contextlib import asynccontextmanager
from typing import Optional

import httpx
import cv2
import paho.mqtt.client as mqtt
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from pydantic import BaseModel

# from app import face_detector
from app import face_recognition

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ================= КОНФИГ =================
MQTT_HOST = os.getenv("MQTT_HOST", "mosquitto")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
MQTT_USER = os.getenv("MQTT_USER", "robot")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", "")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
WHISPER_HOST = os.getenv("WHISPER_HOST", "http://whisper:9000")
PIPER_HOST = os.getenv("PIPER_HOST", "http://piper:5000")
PIPER_VOICE = os.getenv("PIPER_VOICE", "ru_RU-denis-medium")
KNOWLEDGE_DIR = "/app/knowledge"
GESTURES_DIR  = "/app/gestures"
GREETINGS_DIR = "/app/greetings"
ESP_DEVICE    = "esp4"

# --- Face watcher ---
RTSP_URL = "rtsp://mediamtx:8554/tablet"
FACE_WATCH_INTERVAL = 1.5
FACE_LOST_TIMEOUT = 4.0         # сколько секунд без лица = ушёл
FACE_COOLDOWN = 20.0            # через сколько секунд можно приветствовать снова
DIALOG_TIMEOUT = 60.0
RECOGNITION_THRESHOLD = 0.42    # порог косинусной близости
GREETING_KIND = "welcome"       # какой файл играть: welcome / farewell

# ================= MQTT =================
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
mqtt_connected = False


def on_mqtt_connect(client, userdata, flags, rc, properties=None):
    global mqtt_connected
    if rc == 0:
        mqtt_connected = True
        logger.info("MQTT connected")
        client.subscribe("robot/+/status")
        client.subscribe("robot/+/event/move_done")
    else:
        logger.error(f"MQTT connection failed: {rc}")


def on_mqtt_message(client, userdata, msg):
    try:
        payload = msg.payload.decode()
        logger.info(f"MQTT msg on {msg.topic}: {payload}")
    except Exception as e:
        logger.error(f"MQTT msg error: {e}")


mqtt_client.on_connect = on_mqtt_connect
mqtt_client.on_message = on_mqtt_message


# ================= WS =================
class WSManager:
    def __init__(self):
        self.connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.connections.append(ws)
        logger.info(f"WS client connected (total={len(self.connections)})")

    def disconnect(self, ws: WebSocket):
        if ws in self.connections:
            self.connections.remove(ws)
            logger.info(f"WS client disconnected (total={len(self.connections)})")

    async def broadcast(self, msg: dict):
        dead = []
        for ws in self.connections:
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_manager = WSManager()


# ================= FACE STATE =================
class FaceState:
    def __init__(self):
        self.current_person = None          # кто сейчас в кадре
        self.last_face_seen_ts = 0.0
        self.last_greeting_ts = 0.0
        self.last_greeting_person = None
        self.last_user_activity_ts = 0.0
        self.greeting_in_progress = False

    def dialog_active(self) -> bool:
        return (time.time() - self.last_user_activity_ts) < DIALOG_TIMEOUT

    def note_user_activity(self):
        self.last_user_activity_ts = time.time()


face_state = FaceState()

# ================= LIFESPAN =================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting orchestrator...")
    mqtt_client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
    try:
        mqtt_client.connect(MQTT_HOST, MQTT_PORT, 60)
        mqtt_client.loop_start()
        logger.info("MQTT client started")
    except Exception as e:
        logger.error(f"MQTT connect failed: {e}")

    watcher_task = asyncio.create_task(face_watcher())

    yield

    watcher_task.cancel()
    try:
        await watcher_task
    except asyncio.CancelledError:
        pass
    mqtt_client.loop_stop()
    mqtt_client.disconnect()


app = FastAPI(title="Robot Orchestrator", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ================= МОДЕЛИ =================
class TextRequest(BaseModel):
    text: str
    person_id: Optional[str] = None


class GestureRequest(BaseModel):
    name: str


class MultiLangPart(BaseModel):
    text: str
    voice: str


class MultiLangRequest(BaseModel):
    parts: list[MultiLangPart]


# ================= HEALTH =================
@app.get("/health")
async def health():
    return {"status": "ok", "mqtt_connected": mqtt_connected}


@app.get("/state")
async def get_state():
    now = time.time()
    return {
        "face_present": face_state.face_present,
        "last_face_seen_ago": round(now - face_state.last_face_seen_ts, 1) if face_state.last_face_seen_ts else None,
        "last_greeting_ago": round(now - face_state.last_greeting_ts, 1) if face_state.last_greeting_ts else None,
        "last_user_activity_ago": round(now - face_state.last_user_activity_ts, 1) if face_state.last_user_activity_ts else None,
        "dialog_active": face_state.dialog_active(),
        "greeting_in_progress": face_state.greeting_in_progress,
        "ws_clients": len(ws_manager.connections),
    }


# ================= TTS =================
@app.post("/tts")
async def text_to_speech(request: TextRequest):
    face_state.note_user_activity()
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(
                f"{PIPER_HOST}/v1/audio/speech",
                json={
                    "model": "tts-1",
                    "input": request.text,
                    "voice": PIPER_VOICE,
                    "response_format": "wav",
                },
            )
            response.raise_for_status()
            return Response(content=response.content, media_type="audio/wav")
        except httpx.HTTPError as e:
            logger.error(f"Piper TTS error: {e}")
            raise HTTPException(status_code=500, detail=f"TTS error: {e}")


# ================= STT =================
@app.post("/stt")
async def speech_to_text(request: Request):
    face_state.note_user_activity()
    audio_data = await request.body()
    if not audio_data:
        raise HTTPException(status_code=400, detail="Empty audio body")
    logger.info(f"STT request: {len(audio_data)} bytes")

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            files = {"file": ("audio.webm", audio_data, "audio/webm")}
            response = await client.post(
                f"{WHISPER_HOST}/v1/audio/transcriptions",
                files=files,
                data={"model": "whisper-1", "language": "ru"},
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"Whisper STT error: {e}")
            raise HTTPException(status_code=500, detail=f"STT error: {e}")


# ================= LLM =================
@app.post("/chat")
async def chat(request: TextRequest):
    face_state.note_user_activity()

    person_context = ""
    if request.person_id:
        pf = os.path.join(KNOWLEDGE_DIR, f"{request.person_id}.txt")
        if os.path.exists(pf):
            with open(pf, "r", encoding="utf-8") as f:
                person_context = f.read()

    uni_context = ""
    uni_dir = os.path.join(KNOWLEDGE_DIR, "university")
    if os.path.isdir(uni_dir):
        parts = []
        for fname in sorted(os.listdir(uni_dir)):
            if not fname.endswith(".txt"):
                continue
            with open(os.path.join(uni_dir, fname), "r", encoding="utf-8") as f:
                parts.append(f"--- {fname} ---\n{f.read()}")
        uni_context = "\n\n".join(parts)

    system_prompt = (
        "Ты — дружелюбный робот-помощник приёмной комиссии университета. "
        "Отвечай кратко, вежливо и по делу на русском языке. "
        "Используй только информацию из справки ниже.\n\n"
        f"=== СПРАВКА ===\n{uni_context}\n\n"
        f"=== О СОБЕСЕДНИКЕ ===\n{person_context}"
    )

    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            response = await client.post(
                f"{OLLAMA_HOST}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": request.text,
                    "system": system_prompt,
                    "stream": False,
                },
            )
            response.raise_for_status()
            return {"response": response.json().get("response", "")}
        except httpx.HTTPError as e:
            logger.error(f"Ollama error: {e}")
            raise HTTPException(status_code=500, detail=f"LLM error: {e}")


# ================= TTS MULTILANG =================
def _concat_wavs(wav_bytes_list: list[bytes]) -> bytes:
    import io, wave
    if not wav_bytes_list:
        return b""
    if len(wav_bytes_list) == 1:
        return wav_bytes_list[0]

    first = wave.open(io.BytesIO(wav_bytes_list[0]), "rb")
    params = first.getparams()
    first.close()

    out = io.BytesIO()
    writer = wave.open(out, "wb")
    writer.setparams(params)

    for wb in wav_bytes_list:
        r = wave.open(io.BytesIO(wb), "rb")
        writer.writeframes(r.readframes(r.getnframes()))
        r.close()

    writer.close()
    return out.getvalue()


@app.post("/tts_multilang")
async def tts_multilang(req: MultiLangRequest):
    face_state.note_user_activity()
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            wavs = []
            for part in req.parts:
                r = await client.post(
                    f"{PIPER_HOST}/v1/audio/speech",
                    json={
                        "model": "tts-1",
                        "input": part.text,
                        "voice": part.voice,
                        "response_format": "wav",
                    },
                )
                r.raise_for_status()
                wavs.append(r.content)
            combined = _concat_wavs(wavs)
            return Response(content=combined, media_type="audio/wav")
        except httpx.HTTPError as e:
            logger.error(f"TTS multilang error: {e}")
            raise HTTPException(status_code=500, detail=f"TTS error: {e}")


# ================= GREETINGS AUDIO =================
@app.get("/greeting/audio/{name}")
async def greeting_audio(name: str):
    path = os.path.join(GREETINGS_DIR, f"{name}.wav")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Greeting '{name}' not found")
    return FileResponse(path, media_type="audio/wav")


@app.get("/greeting/list")
async def greeting_list():
    if not os.path.isdir(GREETINGS_DIR):
        return {"greetings": []}
    files = [f.replace(".wav", "")
             for f in sorted(os.listdir(GREETINGS_DIR))
             if f.endswith(".wav")]
    return {"greetings": files}


# ================= GESTURES =================
def _publish_gesture_sync(g: dict) -> float:
    servos = g.get("servos", ["1", "2", "3", "4", "5"])
    keyframes = g.get("keyframes", [])
    pre = g.get("pre_action")
    post = g.get("post_action")

    if pre:
        mqtt_client.publish(f"robot/{ESP_DEVICE}/cmd/{pre}", "")
        time.sleep(0.3)

    total = 0.0
    for kf in keyframes:
        angles = kf["angles"]
        ms = kf.get("duration_ms", 800)
        for s_idx, s in enumerate(servos):
            mqtt_client.publish(
                f"robot/{ESP_DEVICE}/servo/{s}/move",
                json.dumps({"angle": int(angles[s_idx]), "ms": int(ms)}),
            )
        time.sleep(ms / 1000.0 + 0.05)
        total += ms / 1000.0

    if post:
        mqtt_client.publish(f"robot/{ESP_DEVICE}/cmd/{post}", "")
        time.sleep(0.2)

    return total


@app.get("/gesture/list")
async def list_gestures():
    if not os.path.isdir(GESTURES_DIR):
        return {"gestures": []}
    files = [f[:-5] for f in sorted(os.listdir(GESTURES_DIR)) if f.endswith(".json")]
    return {"gestures": files}


@app.post("/gesture/play")
async def play_gesture(req: GestureRequest):
    face_state.note_user_activity()
    path = os.path.join(GESTURES_DIR, f"{req.name}.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Gesture '{req.name}' not found")
    with open(path, "r", encoding="utf-8") as f:
        g = json.load(f)
    logger.info(f"Playing gesture '{req.name}'")
    total = await asyncio.to_thread(_publish_gesture_sync, g)
    return {"status": "played", "name": req.name, "duration_sec": round(total, 2)}


# ================= FACE / HANDSHAKE =================
def _grab_rtsp_frame():
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            return None
        for _ in range(5):
            cap.grab()
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


async def _perform_greeting(person_id: str):
    logger.info(f"Performing greeting for '{person_id}'")
    try:
        # 1. Рукопожатие
        path = os.path.join(GESTURES_DIR, "handshake.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                g = json.load(f)
            await asyncio.to_thread(_publish_gesture_sync, g)
        else:
            mqtt_client.publish(f"robot/{ESP_DEVICE}/gesture/shake_hand", "")
            await asyncio.sleep(4)

        # 2. Аудио — ищем greetings/<person>_welcome.wav, если нет — default_welcome.wav
        wav_path = os.path.join(GREETINGS_DIR, f"{person_id}_{GREETING_KIND}.wav")
        audio_name = f"{person_id}_{GREETING_KIND}"
        if not os.path.exists(wav_path):
            wav_path = os.path.join(GREETINGS_DIR, f"default_{GREETING_KIND}.wav")
            audio_name = f"default_{GREETING_KIND}"

        has_audio = os.path.exists(wav_path)
        await ws_manager.broadcast({
            "type": "greeting",
            "person": person_id,
            "audio_url": f"/api/greeting/audio/{audio_name}" if has_audio else None,
            "text": f"Здравствуйте!" if not has_audio else None,
        })
        logger.info(f"Broadcast greeting for '{person_id}' (audio={'yes' if has_audio else 'no'})")
        face_state.note_user_activity()
    finally:
        face_state.greeting_in_progress = False
        face_state.current_person = None
async def face_watcher():
    logger.info(f"Face watcher started (RTSP={RTSP_URL})")
    await asyncio.sleep(5)

    while True:
        try:
            frame = await asyncio.to_thread(_grab_rtsp_frame)
            now = time.time()

            if frame is None:
                await asyncio.sleep(3)
                continue

            faces = await asyncio.to_thread(face_recognition.recognize, frame,
                                            RECOGNITION_THRESHOLD)

            if faces:
                # берём самое крупное лицо
                best = max(faces, key=lambda f:
                           (f["bbox"][2]-f["bbox"][0]) * (f["bbox"][3]-f["bbox"][1]))
                person_id = best["name"]
                score = best["score"]

                face_state.last_face_seen_ts = now

                # новый человек в кадре?
                if person_id != face_state.current_person:
                    logger.info(f"Face appeared: {person_id} (score={score:.2f})")
                    face_state.current_person = person_id

                    if face_state.greeting_in_progress:
                        logger.info("Skip: greeting in progress")
                    elif person_id == "unknown":
                        logger.info("Unknown face, skipping greeting")
                    else:
                        # кулдаун для того же человека
                        since_last = now - face_state.last_greeting_ts
                        same_person = (person_id == face_state.last_greeting_person)
                        if same_person and since_last < FACE_COOLDOWN:
                            logger.info(f"Skip: cooldown {since_last:.1f}s")
                        else:
                            face_state.greeting_in_progress = True
                            face_state.last_greeting_ts = now
                            face_state.last_greeting_person = person_id
                            asyncio.create_task(_perform_greeting(person_id))
            else:
                if face_state.current_person and \
                   (now - face_state.last_face_seen_ts) > FACE_LOST_TIMEOUT:
                    logger.info(f"Face lost: {face_state.current_person}")
                    face_state.current_person = None

            await asyncio.sleep(FACE_WATCH_INTERVAL)
        except Exception as e:
            logger.error(f"face_watcher error: {e}")
            await asyncio.sleep(3)
            
class TriggerRequest(BaseModel):
    person: str = "unknown"


@app.post("/face/trigger")
async def face_trigger(req: TriggerRequest = TriggerRequest()):
    asyncio.create_task(_perform_greeting(req.person))
    return {"status": "triggered", "person": req.person}

@app.post("/face/reload")
async def face_reload():
    face_recognition.reload()
    return {"status": "reloaded"}

@app.post("/handshake")
async def trigger_handshake():
    if not mqtt_connected:
        raise HTTPException(status_code=503, detail="MQTT not connected")
    mqtt_client.publish(f"robot/{ESP_DEVICE}/gesture/shake_hand", "")
    return {"status": "handshake_started"}


@app.post("/cmd/attach")
async def cmd_attach():
    mqtt_client.publish(f"robot/{ESP_DEVICE}/cmd/attach", "")
    return {"status": "sent"}


@app.post("/cmd/detach")
async def cmd_detach():
    mqtt_client.publish(f"robot/{ESP_DEVICE}/cmd/detach", "")
    return {"status": "sent"}


@app.post("/cmd/home")
async def cmd_home():
    mqtt_client.publish(f"robot/{ESP_DEVICE}/cmd/home", "")
    return {"status": "sent"}


# ================= WEBSOCKET =================
@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"ws_events error: {e}")
        ws_manager.disconnect(websocket)


@app.websocket("/ws/audio")
async def ws_audio(websocket: WebSocket):
    await websocket.accept()
    logger.info("WS audio client connected")
    try:
        while True:
            data = await websocket.receive_bytes()
            await websocket.send_json({"status": "received", "bytes": len(data)})
    except WebSocketDisconnect:
        logger.info("WS audio disconnected")
    except Exception as e:
        logger.error(f"WS audio error: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)