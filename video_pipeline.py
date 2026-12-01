"""Videopipeline für Hosn Obi: Modell, Kamera, Overlay, YOLO-Inferenz und MJPEG-Stream.

Die GUI (Hauptdatei) importiert `ai_state`, `overlay` und `AVAILABLE_CAMERAS` von hier und
ruft einmalig `setup(calculate_score)` auf. Die Punkteberechnung bleibt in der Hauptdatei.
Modell: Pfad per Argument, per HOSN_MODEL oder als best.pt neben dieser Datei.
Gerät:  automatisch CUDA (Nvidia) > MPS (Apple Silicon) > CPU; überschreibbar mit HOSN_DEVICE=cpu
Kamera: Standard 1280x720 @ 30 FPS, änderbar mit HOSN_RES=1920x1080
"""
import asyncio
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import torch
from fastapi.responses import StreamingResponse
from nicegui import app
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

import Style

try:
    from pygrabber.dshow_graph import FilterGraph
except ImportError:
    FilterGraph = None

try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:
    enumerate_cameras = None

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
        Path(r"C:\Users\sprin\OneDrive\Bulme\5CHEL\KI\YOLO\runs\detect\train-17\weights\best.pt"),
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


# ==========================================
# 2. OVERLAY (PILLOW, DIREKT INS BILD)
# ==========================================



@lru_cache(maxsize=1)
def font_path() -> str | None:
    for candidate in Style.FONT_CANDIDATES:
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
    return text if font_path() else text.translate(Style.UMLAUT_MAP)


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
            d.line([(X, Y + sy * c), (X, Y), (X + sx * c, Y)], fill=Style.ACCENT, width=lw)
        ty = max(int(24 * k), y1 - 8)
        try:
            bb = d.textbbox((x1, ty), safe_text(label), font=label_font, anchor="ls")
            d.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=Style.PANEL)
        except ValueError:
            pass
        draw_text(d, (x1, ty), label, label_font, Style.ACCENT, anchor="ls")

    # 2. Pulse (wird dünner statt transparent)
    for p in pulses:
        t = (now - p["t0"]) / p["dur"]
        r = ease(t) * 90 * k
        d.ellipse([W / 2 - r, H / 2 - r, W / 2 + r, H / 2 + r],
                  outline=Style.ACCENT, width=max(1, int(4 * k * (1 - t))))

    # 3. Banner (Fläche per Alpha-Mischung nur im Banner-Bereich)
    for b in banners:
        t = (now - b["t0"]) / b["dur"]
        a = ease(t / .15) if t < .15 else (1 - (t - .8) / .2 if t > .8 else 1.0)
        w = W * .62 * (0.92 + 0.08 * ease(min(t / .2, 1)))
        h = H * .22
        cx, cy = W / 2, H / 2
        x0, y0, x1, y1 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
        region = img.crop((x0, y0, x1, y1))
        img.paste(Image.blend(region, Image.new("RGB", region.size, Style.PANEL), 0.82 * a), (x0, y0))
        d.rectangle([x0, y0, x0 + int(4 * k), y1], fill=mix(Style.ACCENT, Style.PANEL, a))
        title = safe_text(b["text"])
        draw_text(d, (cx, cy - h * .10 if b["sub"] else cy), title,
                  fit_font(d, title, w * .92, int(H * .075)), mix(Style.INK, Style.PANEL, a))
        if b["sub"]:
            sub = safe_text(b["sub"])
            draw_text(d, (cx, cy + h * .28), sub,
                      fit_font(d, sub, w * .92, int(H * .035)), mix(Style.MUTE, Style.PANEL, a))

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
            sc, inf, hose = _score_fn(detected)
        else:
            sc, inf, hose = None, "", False

        ai_state.live_boxes = boxes_px
        ai_state.detected_cards = detected
        ai_state.current_score = sc
        ai_state.current_info = inf
        ai_state.is_hose = hose


_score_fn = None  # wird von setup() gesetzt: cards -> (Punkte, Info, ist_hose)


def setup(score_fn) -> None:
    """Registriert die Punkteberechnung und startet die Worker-Threads beim App-Start."""
    global _score_fn
    _score_fn = score_fn
    app.on_startup(lambda: threading.Thread(target=camera_worker, daemon=True).start())
    app.on_startup(lambda: threading.Thread(target=inference_worker, daemon=True).start())
    app.on_shutdown(lambda: setattr(ai_state, "running", False))


# ==========================================
# 4. MJPEG STREAM ENDPOINT FÜR DIE GUI
# ==========================================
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