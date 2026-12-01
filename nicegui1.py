"""Hosn Obi – Scoreboard mit Kamera-Overlay, YOLOv8-Erkennung und Sprachausgabe (reines Python).

Start:   pip install nicegui ultralytics opencv-python pillow cv2-enumerate-cameras
         Windows zusätzlich: pip install pyttsx3
         python hosn_obi.py [pfad/zu/best.pt]
Modell:  Pfad per Argument, per HOSN_MODEL oder als best.pt neben dieser Datei.
Gerät:   automatisch CUDA (Nvidia) > MPS (Apple Silicon) > CPU; überschreibbar mit HOSN_DEVICE=cpu
Kamera:  Standard 1280x720 @ 30 FPS, änderbar mit HOSN_RES=1920x1080
Overlay: wird mit Pillow direkt ins Kamerabild gezeichnet (kein JavaScript).
TTS:     Mac: eingebautes `say` (Stimme Anna), Windows: pyttsx3, optional Piper:
         PIPER_MODEL=/pfad/de_DE-thorsten-medium.onnx python hosn_obi.py
         Die Ausgabe erfolgt am Rechner, nicht im Browser.
Mac:     Beim ersten Start Kamerazugriff für Terminal/PyCharm erlauben.
"""
import asyncio
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import cv2
import numpy as np
import torch
from nicegui import app, ui
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

try:
    from pygrabber.dshow_graph import FilterGraph
except ImportError:
    FilterGraph = None

try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:
    enumerate_cameras = None

try:
    import winsound
except ImportError:
    winsound = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

# ==========================================
# 1. MODELL & ÜBERSETZUNG
# ==========================================
def find_model_path() -> Path:
    candidates = []
    if len(sys.argv) > 1:
        candidates.append(Path(sys.argv[1]))
    if os.environ.get("HOSN_MODEL"):
        candidates.append(Path(os.environ["HOSN_MODEL"]))
    candidates += [
        Path(__file__).resolve().with_name("best.pt"),
        Path(r"weights/best.pt"),
    ]
    for c in candidates:
        if c.exists():
            return c
    print("Fehler: Modelldatei nicht gefunden. Gesucht in:")
    for c in candidates:
        print("  ", c)
    print("Tipp: python hosn_obi.py /pfad/zu/best.pt  oder  HOSN_MODEL=/pfad/zu/best.pt")
    sys.exit(1)


def pick_device():
    forced = os.environ.get("HOSN_DEVICE")
    if forced:
        return int(forced) if forced.isdigit() else forced
    if torch.cuda.is_available():
        return 0
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


MODEL_PATH = find_model_path()
DEVICE = pick_device()
print(f"Modell: {MODEL_PATH} | Gerät: {DEVICE}")

model = YOLO(str(MODEL_PATH))

SUITS = {"bundeva": "Schelle", "crvena": "Herz", "zelena": "Laub", "zir": "Eichel"}
RANKS = {
    "as": ("As", 11),
    "kralj": ("König", 10),
    "dama": ("Ober", 10),
    "decko": ("Unter", 10),
    "deset": ("10", 10),
    "devet": ("9", 9),
    "osam": ("8", 8),
    "sedam": ("7", 7),
}
TRANSLATION_TABLE = {
    f"{rk}-{sk}": (suit, rank, pts)
    for rk, (rank, pts) in RANKS.items()
    for sk, suit in SUITS.items()
}


def translate_class_name(raw_name: str):
    clean_name = raw_name.lower().strip()
    if clean_name in TRANSLATION_TABLE:
        suit, rank, pts = TRANSLATION_TABLE[clean_name]
        return suit, rank, pts, f"{suit}_{rank}"
    return "Unbekannt", raw_name, 0, raw_name


HOSE_POINTS = 0  # Punkte, die der Besitzer der Hose bekommt
LOCH_POINTS = 0  # Punkte für ein Loch (3 verschiedene Farben) - bei Bedarf anpassen


def calculate_score(cards):
    """Gibt (Punkte, Info, ist_hose) zurück. Hose = 31 in einer Farbe (As + 2x 10er-Karte). Loch = 3 verschiedene Farben (eigene Wertung, keine Hose)."""
    ranks = [c[1] for c in cards]
    if ranks[0] == ranks[1] == ranks[2]:
        return 30.5, f"3 Gleiche ({ranks[0]})", False

    suits = {c[0] for c in cards}
    if len(suits) == 3 and "Unbekannt" not in suits:
        return LOCH_POINTS, "Loch (3 verschiedene Farben)", False

    color_sums = defaultdict(int)
    for suit, _, pts in cards:
        color_sums[suit] += pts

    best_suit = max(color_sums, key=color_sums.get)
    max_pts = color_sums[best_suit]

    # 3 Karten einer Farbe mit Wert 31 (As + 2x 10er-Karte) = Hose
    if len(suits) == 1 and best_suit != "Unbekannt" and max_pts == 31:
        return HOSE_POINTS, f"Hose (31 in {best_suit})", True

    return max_pts, f"{best_suit} ({max_pts} Pkt)", False


# ==========================================
# 2. OVERLAY (PILLOW, DIREKT INS BILD)
# ==========================================
ACCENT = (212, 169, 90)
INK = (232, 228, 216)
MUTE = (138, 154, 143)
PANEL = (14, 20, 17)

FONT_CANDIDATES = (
    # Windows
    "segoeuib.ttf", "arialbd.ttf", "arial.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    # Linux
    "DejaVuSans-Bold.ttf", "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
UMLAUT_MAP = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue",
                            "ß": "ss", "–": "-", "·": "|"})


@lru_cache(maxsize=1)
def font_path() -> str | None:
    for candidate in FONT_CANDIDATES:
        try:
            ImageFont.truetype(candidate, 12)
            return candidate
        except OSError:
            continue
    print("Warnung: Keine Unicode-Schrift gefunden, Umlaute werden umschrieben.")
    return None


@lru_cache(maxsize=64)
def get_font(size: int):
    path = font_path()
    if path:
        return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def safe_text(text: str) -> str:
    """Ohne Unicode-Schrift Umlaute umschreiben, damit nichts Kaputtes angezeigt wird."""
    return text if font_path() else text.translate(UMLAUT_MAP)


def fit_font(d, text: str, max_w: float, size: int):
    while size > 12:
        f = get_font(size)
        if d.textlength(text, font=f) <= max_w:
            return f
        size -= 2
    return get_font(12)


def ease(t: float) -> float:
    return 1 - (1 - t) ** 3


def mix(fg, bg, a: float):
    return tuple(int(b + (f - b) * a) for f, b in zip(fg, bg))


def draw_text(d, xy, text, font, fill, anchor="mm"):
    text = safe_text(text)
    try:
        d.text(xy, text, font=font, fill=fill, anchor=anchor)
    except ValueError:  # Fallback-Font ohne Anker-Unterstützung
        d.text(xy, text, font=font, fill=fill)


class OverlayState:
    """Thread-sicherer Speicher für zeitlich begrenzte Overlays (Banner, Pulse)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.banners: list[dict] = []
        self.pulses: list[dict] = []

    def banner(self, text: str, sub: str = "", dur: float = 2.8):
        with self.lock:
            self.banners.append({"text": text, "sub": sub, "t0": time.time(), "dur": dur})

    def pulse(self, dur: float = 1.4):
        with self.lock:
            self.pulses.append({"t0": time.time(), "dur": dur})

    def snapshot(self):
        now = time.time()
        with self.lock:
            self.banners = [b for b in self.banners if now - b["t0"] < b["dur"]]
            self.pulses = [p for p in self.pulses if now - p["t0"] < p["dur"]]
            return list(self.banners), list(self.pulses), now


overlay = OverlayState()


def render_overlay(frame, boxes):
    """Zeichnet YOLO-Boxen, Banner und Pulse direkt aufs Bild (BGR rein, BGR raus)."""
    banners, pulses, now = overlay.snapshot()
    if not boxes and not banners and not pulses:
        return frame  # Schnellpfad: nichts zu zeichnen

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    W, H = img.size
    d = ImageDraw.Draw(img)
    k = max(1.0, H / 720)  # Linien und Schrift wachsen mit der Auflösung

    # 1. Live-Erkennungen (Eck-Markierungen + Label)
    c = int(18 * k)
    lw = max(2, int(3 * k))
    label_font = get_font(max(13, int(H / 40)))
    for label, x1, y1, x2, y2 in boxes:
        for X, Y, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            d.line([(X, Y + sy * c), (X, Y), (X + sx * c, Y)], fill=ACCENT, width=lw)
        ty = max(int(24 * k), y1 - 8)
        try:
            bb = d.textbbox((x1, ty), safe_text(label), font=label_font, anchor="ls")
            d.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=PANEL)
        except ValueError:
            pass
        draw_text(d, (x1, ty), label, label_font, ACCENT, anchor="ls")

    # 2. Pulse (wird dünner statt transparent)
    for p in pulses:
        t = (now - p["t0"]) / p["dur"]
        r = ease(t) * 90 * k
        d.ellipse([W / 2 - r, H / 2 - r, W / 2 + r, H / 2 + r],
                  outline=ACCENT, width=max(1, int(4 * k * (1 - t))))

    # 3. Banner (Fläche per Alpha-Mischung nur im Banner-Bereich)
    for b in banners:
        t = (now - b["t0"]) / b["dur"]
        a = ease(t / .15) if t < .15 else (1 - (t - .8) / .2 if t > .8 else 1.0)
        w = W * .62 * (0.92 + 0.08 * ease(min(t / .2, 1)))
        h = H * .22
        cx, cy = W / 2, H / 2
        x0, y0, x1, y1 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
        region = img.crop((x0, y0, x1, y1))
        img.paste(Image.blend(region, Image.new("RGB", region.size, PANEL), 0.82 * a), (x0, y0))
        d.rectangle([x0, y0, x0 + int(4 * k), y1], fill=mix(ACCENT, PANEL, a))
        title = safe_text(b["text"])
        draw_text(d, (cx, cy - h * .10 if b["sub"] else cy), title,
                  fit_font(d, title, w * .92, int(H * .075)), mix(INK, PANEL, a))
        if b["sub"]:
            sub = safe_text(b["sub"])
            draw_text(d, (cx, cy + h * .28), sub,
                      fit_font(d, sub, w * .92, int(H * .035)), mix(MUTE, PANEL, a))

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ==========================================
# 3. KAMERA & KI-WORKER (HINTERGRUND-THREAD)
# ==========================================
if sys.platform == "win32":
    CAM_BACKEND = cv2.CAP_DSHOW
elif sys.platform == "darwin":
    CAM_BACKEND = cv2.CAP_AVFOUNDATION
else:
    CAM_BACKEND = cv2.CAP_V4L2

CAM_WIDTH, CAM_HEIGHT, CAM_FPS = 1280, 720, 30
_res = os.environ.get("HOSN_RES", "").lower()
if "x" in _res:
    try:
        CAM_WIDTH, CAM_HEIGHT = (int(v) for v in _res.split("x"))
    except ValueError:
        print("HOSN_RES ungültig, benutze 1280x720")


def open_camera(index: int):
    cap = cv2.VideoCapture(index, CAM_BACKEND)
    if cap.isOpened():
        if sys.platform == "win32":  # DirectShow liefert mit MJPG deutlich mehr Bilder pro Sekunde
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _mac_camera_names() -> list[str]:
    try:
        import AVFoundation  # optional: pip install pyobjc-framework-AVFoundation
        devices = AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeVideo)
        names = [str(d.localizedName()) for d in devices]
        if names:
            return names
    except Exception:
        pass
    try:
        out = subprocess.run(["system_profiler", "SPCameraDataType", "-json"],
                             capture_output=True, text=True, timeout=10).stdout
        return [c["_name"] for c in json.loads(out).get("SPCameraDataType", []) if c.get("_name")]
    except Exception:
        return []


def _linux_camera_names() -> list[str]:
    names = []
    for i in range(10):
        f = Path(f"/sys/class/video4linux/video{i}/name")
        names.append(f.read_text().strip() if f.exists() else "")
    return names


def camera_works(index: int) -> bool:
    """Öffnet die Kamera und wartet bis zu ~2 s auf das erste Bild (Mac-Kameras brauchen Aufwärmzeit)."""
    cap = open_camera(index)
    try:
        if not cap.isOpened():
            return False
        for _ in range(20):
            ok, frame = cap.read()
            if ok and frame is not None:
                return True
            time.sleep(0.1)
        return False
    finally:
        cap.release()


def _dedupe_labels(labels: dict) -> dict:
    values = list(labels.values())
    return {i: (f"{n} ({i})" if values.count(n) > 1 else n) for i, n in labels.items()}


def get_camera_list():
    # Bevorzugt: cv2-enumerate-cameras liefert Namen mit exakt den Indizes, die OpenCV verwendet
    if enumerate_cameras is not None:
        try:
            cams = enumerate_cameras(CAM_BACKEND)
            if cams:
                return _dedupe_labels({c.index: str(c.name) for c in cams})
        except Exception as e:
            print("cv2-enumerate-cameras fehlgeschlagen:", e)
    print("Hinweis: pip install cv2-enumerate-cameras für korrekte Kameranamen")
    names: list[str] = []
    if FilterGraph is not None:
        try:
            names = list(FilterGraph().get_input_devices())
        except Exception as e:
            print("Konnte Kameranamen nicht auslesen:", e)
    if not names:
        if sys.platform == "darwin":
            names = _mac_camera_names()
        elif sys.platform.startswith("linux"):
            names = _linux_camera_names()

    if sys.platform == "win32" and names:
        indices = list(range(len(names)))  # DirectShow-Reihenfolge = Listenreihenfolge
    else:
        indices = [i for i in range(max(5, len(names))) if camera_works(i)]
    if not indices:
        indices = [0]

    labels = {i: (names[i] if i < len(names) and names[i] else f"Kamera {i}") for i in indices}
    all_labels = list(labels.values())
    return {i: (f"{n} ({i})" if all_labels.count(n) > 1 else n) for i, n in labels.items()}


AVAILABLE_CAMERAS = get_camera_list()

default_cam = next(iter(AVAILABLE_CAMERAS))
for idx, name in AVAILABLE_CAMERAS.items():
    if not re.search(r"\b(integrated|ir|infrared|laptop|obs|virtual|facetime)\b", name.lower()):
        default_cam = idx
        break


class AIState:
    def __init__(self):
        self.camera_index = default_cam
        self.camera_changed = False
        self.latest_jpeg: bytes | None = None
        self.detected_cards = []  # Liste von (suit, rank, pts)
        self.current_score = None
        self.current_info = ""
        self.is_hose = False
        self.latest_frame = None
        self.frame_id = 0
        self.live_boxes = []  # (label, x1, y1, x2, y2) in Pixeln
        self.cam_status = "Starte Kamera..."
        self.running = True


ai_state = AIState()


def camera_worker():
    """Liest Bilder so schnell wie möglich, zeichnet das Overlay und liefert den Stream."""
    cap = open_camera(ai_state.camera_index)
    error_count = 0

    while ai_state.running:
        if ai_state.camera_changed:
            if cap is not None:
                cap.release()
            time.sleep(0.3)
            cap = open_camera(ai_state.camera_index)
            ai_state.camera_changed = False
            ai_state.latest_jpeg = None
            ai_state.latest_frame = None
            ai_state.live_boxes = []
            ai_state.detected_cards = []
            error_count = 0

        if cap is None or not cap.isOpened():
            ai_state.cam_status = "Kamera nicht verfügbar"
            time.sleep(0.2)
            continue

        ret, frame = cap.read()
        if not ret or frame is None:
            error_count += 1
            if error_count > 15:
                cap.release()
                cap = None
                ai_state.cam_status = "Kein Bildsignal"
            time.sleep(0.05)
            continue

        error_count = 0
        ai_state.cam_status = "Live (KI aktiv)"
        ai_state.latest_frame = frame
        ai_state.frame_id += 1

        composed = render_overlay(frame, ai_state.live_boxes)
        ok, buffer = cv2.imencode(".jpg", composed, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            ai_state.latest_jpeg = buffer.tobytes()

    if cap is not None:
        cap.release()


def inference_worker():
    """Läuft getrennt vom Videostream, damit das Bild flüssig bleibt."""
    last_id = -1
    while ai_state.running:
        frame = ai_state.latest_frame
        if frame is None or ai_state.frame_id == last_id:
            time.sleep(0.01)
            continue
        last_id = ai_state.frame_id

        try:
            results = model.predict(source=frame, conf=0.45, device=DEVICE, verbose=False)
        except Exception as e:
            print("YOLO-Fehler:", e)
            time.sleep(0.5)
            continue
        r = results[0]

        detected = []
        boxes_px = []
        for box in r.boxes:
            cls_id = int(box.cls)
            conf = float(box.conf)
            raw_name = str(r.names[cls_id])
            suit, rank, pts, label = translate_class_name(raw_name)
            detected.append((suit, rank, pts))
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes_px.append((f"{label} {conf:.2f}", x1, y1, x2, y2))

        if len(detected) == 3:
            sc, inf, hose = calculate_score(detected)
        else:
            sc, inf, hose = None, "", False

        ai_state.live_boxes = boxes_px
        ai_state.detected_cards = detected
        ai_state.current_score = sc
        ai_state.current_info = inf
        ai_state.is_hose = hose


app.on_startup(lambda: threading.Thread(target=camera_worker, daemon=True).start())
app.on_startup(lambda: threading.Thread(target=inference_worker, daemon=True).start())
app.on_shutdown(lambda: setattr(ai_state, "running", False))


# ==========================================
# 4. MJPEG STREAM ENDPOINT FÜR DIE GUI
# ==========================================
from fastapi.responses import StreamingResponse


async def mjpeg_generator():
    while ai_state.running:
        if ai_state.latest_jpeg:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + ai_state.latest_jpeg + b"\r\n"
            )
        await asyncio.sleep(0.03)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================
# 5. SPRACHAUSGABE (SERVERSEITIG)
# ==========================================
TTS_DIR = Path(tempfile.mkdtemp(prefix="hosn_tts_"))
tts_lock = threading.Lock()


def play_wav(path: Path) -> bool:
    try:
        if winsound is not None:
            winsound.PlaySound(str(path), winsound.SND_FILENAME)
            return True
        player = "afplay" if sys.platform == "darwin" else "aplay"
        if shutil.which(player):
            return subprocess.run([player, str(path)], stderr=subprocess.DEVNULL).returncode == 0
    except Exception as e:
        print("[TTS] Wiedergabe fehlgeschlagen:", e)
    return False


def _speak_blocking(text: str) -> None:
    with tts_lock:
        piper_model = os.environ.get("PIPER_MODEL")
        if piper_model and shutil.which("piper"):
            wav = TTS_DIR / f"{uuid.uuid4().hex}.wav"
            res = subprocess.run(
                ["piper", "--model", piper_model, "--output_file", str(wav)],
                input=text.encode(), stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                played = play_wav(wav)
                wav.unlink(missing_ok=True)
                if played:
                    return

        if sys.platform == "darwin" and shutil.which("say"):
            if subprocess.run(["say", "-v", "Anna", text], stderr=subprocess.DEVNULL).returncode != 0:
                subprocess.run(["say", text])
            return

        if pyttsx3 is not None:
            engine = pyttsx3.init()
            for v in engine.getProperty("voices"):
                if "german" in v.name.lower() or "de-" in str(v.id).lower() or "deu" in str(v.id).lower():
                    engine.setProperty("voice", v.id)
                    break
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        else:
            print("[TTS] Weder Piper noch pyttsx3 verfügbar:", text)


async def speak(text: str) -> None:
    await asyncio.to_thread(_speak_blocking, text)


async def announce(title: str, sub: str = "", say: str | None = None) -> None:
    overlay.banner(title, sub)
    await speak(say or f"{title}. {sub}")


# ==========================================
# 6. GUI
# ==========================================
MIN_PLAYERS, MAX_PLAYERS, START_LIVES = 2, 20, 3

players: list[dict] = [
    {"id": uuid.uuid4().hex, "name": f"Spieler {i + 1}", "points": 0, "lives": START_LIVES}
    for i in range(2)
]
active_player_idx = 0

CSS = """
:root { --bg:#0e1411; --panel:#151d18; --line:#26332b; --ink:#e8e4d8; --mute:#8a9a8f; --accent:#d4a95a; --bad:#c2574a; }
body { background:var(--bg); color:var(--ink); font-family: "Inter","Segoe UI",system-ui,sans-serif; margin:0; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:14px; }
.stage { position:relative; aspect-ratio:16/9; background:#050806; border-radius:14px; overflow:hidden; border:1px solid var(--line); }
.stage img { position:absolute; inset:0; width:100%; height:100%; object-fit:fill; }
.eyebrow { font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:var(--mute); }
.prow { display:grid; grid-template-columns: auto 1fr auto auto auto; gap:10px; align-items:center;
        padding:8px 12px; border-bottom:1px solid var(--line); transition: background 0.15s; }
.prow:last-child { border-bottom:none; }
.prow.active { background: rgba(212, 169, 90, 0.12); border-left: 3px solid var(--accent); }
.prow.out { opacity:.35; }
.dot { width:10px; height:10px; border-radius:50%; background:var(--accent); display:inline-block; margin-left:4px; }
.dot.off { background:transparent; border:1px solid var(--mute); }
.q-field__control { color:var(--ink) !important; }
.btn-ghost { background:transparent !important; border:1px solid var(--line); color:var(--ink) !important; }
.btn-main  { background:var(--accent) !important; color:#1a1408 !important; font-weight:600; }
"""


def next_alive(start: int) -> int | None:
    for offset in range(1, len(players) + 1):
        nxt = (start + offset) % len(players)
        if players[nxt]["lives"] > 0:
            return nxt
    return None


async def ask_hose_holder(alive: list[dict], cards_str: str):
    """Popup: Wer hat die Hose? Gibt Spieler-ID, 'mitte' oder None (abgebrochen) zurück."""
    options = {p["id"]: p["name"] for p in alive}
    options["mitte"] = "In der Mitte"
    with ui.dialog().props("persistent") as dlg, ui.card().classes("panel gap-3").style("min-width:360px"):
        ui.label("Hose erkannt").classes("text-xl font-semibold")
        ui.label(cards_str).classes("eyebrow")
        ui.label("Wer hat die Hose?").classes("text-sm")
        radio = ui.radio(options, value="mitte").props("dark color=amber")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Abbrechen", on_click=lambda: dlg.submit(None)).props("flat").classes("btn-ghost")
            ui.button("Weiter", on_click=lambda: dlg.submit(radio.value)).props("unelevated").classes("btn-main")
    result = await dlg
    dlg.delete()
    return result


async def ask_points(others: list[dict]):
    """Popup: Punkte der übrigen Spieler. Gibt {id: punkte} oder None (abgebrochen) zurück."""
    inputs = {}
    with ui.dialog().props("persistent") as dlg, ui.card().classes("panel gap-3").style("min-width:360px"):
        ui.label("Punkte der anderen Spieler").classes("text-xl font-semibold")
        ui.label("Bitte die Punkte eintragen").classes("eyebrow")
        for p in others:
            inputs[p["id"]] = ui.number(label=p["name"], value=0, min=0, step=0.5, format="%g") \
                .props("dense outlined dark").classes("w-full")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Abbrechen", on_click=lambda: dlg.submit(None)).props("flat").classes("btn-ghost")
            ui.button("Übernehmen", on_click=lambda: dlg.submit(
                {pid: float(n.value or 0) for pid, n in inputs.items()})).props("unelevated").classes("btn-main")
    result = await dlg
    dlg.delete()
    return result


@ui.page("/")
async def index():
    ui.add_css(CSS)
    ui.dark_mode(True)

    with ui.row().classes("w-full items-center justify-between px-6 py-4"):
        with ui.column().classes("gap-0"):
            ui.label("Hosn Obi").classes("text-2xl font-semibold tracking-tight")
            ui.label("Automatische KI-Auswertung").classes("eyebrow")
        status = ui.label(ai_state.cam_status).classes("eyebrow")

    with ui.row().classes("w-full no-wrap gap-5 px-6 pb-6 items-start"):
        # ---------- links: Kamera (Overlay ist bereits im Bild) ----------
        with ui.column().classes("gap-3").style("flex:1 1 0; min-width:0"):
            ui.html('<div class="stage"><img id="cam" src="/video_feed" /></div>',
                    sanitize=False).classes("w-full")

            with ui.row().classes("w-full items-center gap-3"):
                def on_cam(e):
                    if e.value is not None:
                        ai_state.camera_index = e.value
                        ai_state.camera_changed = True

                ui.select(
                    options=AVAILABLE_CAMERAS,
                    value=ai_state.camera_index,
                    label="Kamera",
                    on_change=on_cam,
                ).props("dense outlined dark").classes("w-72")

                ai_status_lbl = ui.label("Karten im Bild: 0 / 3") \
                    .classes("text-sm font-medium").style("color: var(--mute)")
                ui.space()

                async def handle_hose(cards_str: str) -> None:
                    alive = [p for p in players if p["lives"] > 0]
                    if not alive:
                        return
                    holder_id = await ask_hose_holder(alive, cards_str)
                    if holder_id is None:
                        return
                    holder = next((p for p in alive if p["id"] == holder_id), None)
                    others = [p for p in alive if p is not holder]
                    values = {}
                    if others:
                        values = await ask_points(others)
                        if values is None:
                            return
                    if holder is not None:
                        holder["points"] = HOSE_POINTS
                    for p in others:
                        p["points"] = values.get(p["id"], 0)
                    board.refresh()
                    overlay.pulse()
                    if holder is not None:
                        await announce(f"Hose: {holder['name']}", cards_str, f"{holder['name']} hat die Hose.")
                    else:
                        await announce("Hose in der Mitte", cards_str, "Die Hose liegt in der Mitte.")

                async def capture_for_active():
                    global active_player_idx
                    cards = list(ai_state.detected_cards)
                    score, info, hose = ai_state.current_score, ai_state.current_info, ai_state.is_hose
                    if len(cards) != 3 or score is None:
                        ui.notify("Es müssen genau 3 Karten erkannt werden!", type="warning")
                        return
                    if not players:
                        return
                    cards_str = ", ".join(f"{c[0]} {c[1]}" for c in cards)

                    if hose:
                        await handle_hose(cards_str)
                        return

                    p = players[active_player_idx % len(players)]
                    p["points"] = score

                    nxt = next_alive(active_player_idx)
                    if nxt is not None:
                        active_player_idx = nxt

                    board.refresh()
                    overlay.pulse()
                    await announce(
                        f"{p['name']}: {p['points']} Pkt",
                        f"{info} ({cards_str})",
                        f"{p['name']} hat {str(p['points']).replace('.', ',')} Punkte.",
                    )

                capture_btn = ui.button("Karten übernehmen", icon="check", on_click=capture_for_active) \
                    .props("unelevated dense").classes("btn-main")
                capture_btn.disable()

                ui.button("Sprechen testen", on_click=lambda: speak("Hosn obi!")) \
                    .props("flat dense").classes("btn-ghost")

            # Status-Sync (Overlay selbst wird im Kamera-Thread gezeichnet)
            def sync_status():
                status.set_text(ai_state.cam_status)
                n = len(ai_state.detected_cards)
                if n == 3 and ai_state.current_score is not None:
                    if ai_state.is_hose:
                        ai_status_lbl.set_text(f"Hose erkannt – {ai_state.current_info}")
                    else:
                        ai_status_lbl.set_text(f"Erkannt: {ai_state.current_score} Pkt – {ai_state.current_info}")
                    ai_status_lbl.style("color: var(--accent)")
                    capture_btn.enable()
                else:
                    ai_status_lbl.set_text(f"Karten im Bild: {n} / 3")
                    ai_status_lbl.style("color: var(--mute)")
                    capture_btn.disable()

            ui.timer(0.2, sync_status)

        # ---------- rechts: Spieler ----------
        with ui.column().classes("gap-3").style("width:450px; flex:0 0 450px"):
            with ui.column().classes("panel w-full gap-0"):
                with ui.row().classes("w-full items-center justify-between px-4 pt-3 pb-2"):
                    ui.label("Spieler (Klick = Am Zug)").classes("eyebrow")
                    count = ui.label().classes("eyebrow")

                @ui.refreshable
                def board():
                    global active_player_idx
                    if players:
                        active_player_idx %= len(players)
                    count.set_text(f"{len(players)} / {MAX_PLAYERS}")
                    with ui.scroll_area().classes("w-full").style("height:min(56vh,560px)"):
                        for idx, p in enumerate(players):
                            out = p["lives"] <= 0
                            is_active = (idx == active_player_idx) and not out
                            row_cls = "prow" + (" out" if out else "") + (" active" if is_active else "")

                            def select_player(i=idx):
                                global active_player_idx
                                active_player_idx = i
                                board.refresh()

                            with ui.element("div").classes(row_cls):
                                ui.button(icon="play_arrow" if is_active else "radio_button_unchecked",
                                          on_click=select_player) \
                                    .props("flat round dense size=sm") \
                                    .style("color: var(--accent)" if is_active else "color: var(--mute)")
                                ui.input(value=p["name"], on_change=lambda e, p=p: p.update(name=e.value)) \
                                    .props("dense borderless dark").classes("font-medium")
                                ui.number(value=p["points"], min=0, step=0.5, format="%g",
                                          on_change=lambda e, p=p: p.update(points=float(e.value or 0))) \
                                    .props("dense outlined dark").classes("w-20")
                                with ui.row().classes("items-center gap-0 w-20 justify-end"):
                                    for i in range(START_LIVES):
                                        ui.element("span").classes("dot" + ("" if i < p["lives"] else " off"))
                                with ui.row().classes("gap-0 no-wrap"):
                                    ui.button(icon="heart_broken", on_click=lambda p=p: lose_life(p)) \
                                        .props("flat round dense size=sm")
                                    ui.button(icon="close", on_click=lambda p=p: remove(p)) \
                                        .props("flat round dense size=sm color=grey")

                board()

                with ui.row().classes("w-full px-3 py-3 gap-2").style("border-top:1px solid var(--line)"):
                    def add():
                        if len(players) >= MAX_PLAYERS:
                            ui.notify(f"Maximal {MAX_PLAYERS} Spieler", type="warning")
                            return
                        players.append({"id": uuid.uuid4().hex, "name": f"Spieler {len(players) + 1}",
                                        "points": 0, "lives": START_LIVES})
                        board.refresh()

                    def remove(p):
                        if len(players) <= MIN_PLAYERS:
                            ui.notify(f"Mindestens {MIN_PLAYERS} Spieler", type="warning")
                            return
                        players.remove(p)
                        board.refresh()

                    async def lose_life(p):
                        p["lives"] = max(0, p["lives"] - 1)
                        board.refresh()
                        await announce(p["name"], "verliert ein Leben", f'{p["name"]} verliert ein Leben')

                    ui.button("Spieler", icon="add", on_click=add).props("flat dense").classes("btn-ghost")

            with ui.row().classes("w-full gap-2"):
                async def evaluate():
                    global active_player_idx
                    alive = [p for p in players if p["lives"] > 0]
                    if not alive:
                        return

                    best = max(alive, key=lambda p: p["points"])
                    worst = min(alive, key=lambda p: p["points"])
                    losers = [p for p in alive if p["points"] == worst["points"]]

                    for loser in losers:
                        loser["lives"] = max(0, loser["lives"] - 1)

                    board.refresh()
                    loser_names = ", ".join(p["name"] for p in losers)

                    remaining = [p for p in players if p["lives"] > 0]
                    if len(remaining) <= 1:
                        winner_name = remaining[0]["name"] if remaining else best["name"]
                        overlay.pulse()
                        await announce(
                            f"Sieg: {winner_name}!",
                            f"{loser_names} ist ausgeschieden · Spiel beendet",
                            f"Hosn obi! {loser_names} hat keine Leben mehr. {winner_name} gewinnt das Spiel!",
                        )
                        return

                    if players[active_player_idx % len(players)]["lives"] <= 0:
                        for i, p in enumerate(players):
                            if p["lives"] > 0:
                                active_player_idx = i
                                break
                        board.refresh()

                    if best["points"] == 31:
                        await announce(
                            "Hosn obi!",
                            f"{best['name']} (31) · {loser_names} -1 Leben",
                            f"Hosn obi! {best['name']} hat einunddreißig. {loser_names} verliert ein Leben.",
                        )
                    else:
                        pts = str(worst["points"]).replace(".", ",")
                        if len(losers) > 1:
                            say = (f"Gleichstand. {loser_names} haben jeweils {pts} Punkte "
                                   f"und verlieren jeweils ein Leben.")
                        else:
                            say = f"Runde beendet. {loser_names} hat mit {pts} Punkten am wenigsten und verliert ein Leben."
                        await announce(
                            f"{loser_names} -1 Leben",
                            f"Niedrigste Punkte: {worst['points']:g} Pkt",
                            say,
                        )

                def new_round():
                    global active_player_idx
                    for p in players:
                        p["points"] = 0
                    for i, p in enumerate(players):
                        if p["lives"] > 0:
                            active_player_idx = i
                            break
                    board.refresh()
                    overlay.pulse()

                def reset():
                    global active_player_idx
                    for p in players:
                        p.update(points=0, lives=START_LIVES)
                    active_player_idx = 0
                    board.refresh()

                ui.button("Runde auswerten", on_click=evaluate).props("unelevated").classes("btn-main flex-1")
                ui.button("Neue Runde", on_click=new_round).props("flat").classes("btn-ghost")
                ui.button("Reset", on_click=reset).props("flat").classes("btn-ghost")


ui.run(title="Hosn Obi", dark=True, reload=False, port=8080)