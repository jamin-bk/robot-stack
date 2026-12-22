import json
import urllib.request

text = open("salamat_ru.txt", "r", encoding="utf-8").read().strip()

payload = {
    "model": "tts-1",
    "input": text,
    "voice": "ru_RU-ruslan-medium",
    "response_format": "wav",
}

req = urllib.request.Request(
    "http://localhost:5000/v1/audio/speech",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

with urllib.request.urlopen(req, timeout=180) as resp:
    wav = resp.read()

with open("salamat_ru_raw.wav", "wb") as f:
    f.write(wav)

print(f"Saved salamat_ru_raw.wav ({len(wav)} bytes)")
