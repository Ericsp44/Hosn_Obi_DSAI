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