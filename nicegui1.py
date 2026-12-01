from collections import defaultdict
import uuid

from nicegui import ui

import Style
import video_pipeline
from video_pipeline import AVAILABLE_CAMERAS, ai_state, overlay

HOSE_POINTS = 31  # Punkte, die der Besitzer der Hose bekommt
MAX_POINTS = 31  # höchstmögliche Punktzahl
LOCH_POINTS = 0  # Punkte für ein Loch (3 verschiedene Farben) - bei Bedarf anpassen

CARD_VALUES = {
    "ass": 11, "as": 11, "sau": 11,
    "koenig": 10, "könig": 10,
    "ober": 10,
    "unter": 10,
    "zehn": 10, "zehner": 10, "10": 10,
    "neun": 9, "neuner": 9, "9": 9,
    "acht": 8, "achter": 8, "8": 8,
    "sieben": 7, "siebener": 7, "7": 7,
}

SUIT_NAMES = {
    "herz": "Herz",
    "schellen": "Schellen",
    "eichel": "Eichel",
    "laub": "Laub",
    "gras": "Laub",
    "pik": "Laub",
}

RANK_NAMES = {
    "ass": "Ass", "as": "Ass", "sau": "Sau",
    "koenig": "König", "könig": "König",
    "ober": "Ober",
    "unter": "Unter",
    "zehn": "10", "zehner": "10", "10": "10",
    "neun": "9", "neuner": "9", "9": "9",
    "acht": "8", "achter": "8", "8": "8",
    "sieben": "7", "siebener": "7", "7": "7",
}


def parse_card(card):
    """Zerlegt z. B. ('Unbekannt', 'neun-herz', 0) in ('Herz', '9', 9)."""
    suit, rank, pts = card
    raw_label = rank if suit == "Unbekannt" else f"{rank}-{suit}"

    if "-" in raw_label:
        raw_rank, raw_suit = raw_label.lower().split("-", 1)
        parsed_suit = SUIT_NAMES.get(raw_suit, raw_suit.capitalize())
        parsed_rank = RANK_NAMES.get(raw_rank, raw_rank.capitalize())
        parsed_pts = CARD_VALUES.get(raw_rank, 0)
        return parsed_suit, parsed_rank, parsed_pts

    if pts == 0:
        pts = CARD_VALUES.get(rank.lower(), 0)
    return suit, rank, pts


def calculate_score(cards):
    """Gibt (Punkte, Info, ist_hose) zurück. Hose = 31 in einer Farbe (As + 2x 10er-Karte). Loch = 3 verschiedene Farben (eigene Wertung, keine Hose)."""
    parsed_cards = [parse_card(c) for c in cards]

    ranks = [c[1] for c in parsed_cards]
    if ranks[0] == ranks[1] == ranks[2]:
        return 30.5, f"3 Gleiche ({ranks[0]})", False

    suits = {c[0] for c in parsed_cards}
    if len(suits) == 3 and "Unbekannt" not in suits:
        return LOCH_POINTS, "Loch (3 verschiedene Farben)", False

    color_sums = defaultdict(int)
    for suit, _, pts in parsed_cards:
        color_sums[suit] += pts

    best_suit = max(color_sums, key=color_sums.get)
    max_pts = color_sums[best_suit]

    # 3 Karten einer Farbe mit Wert 31 (As + 2x 10er-Karte) = Hose
    if len(suits) == 1 and best_suit != "Unbekannt" and max_pts == 31:
        return HOSE_POINTS, f"Hose (31 in {best_suit})", True

    return max_pts, f"{best_suit} ({max_pts} Pkt)", False


video_pipeline.setup(calculate_score)


# ==========================================
# 5. MELDUNGEN (NUR BANNER IM KAMERABILD)
# ==========================================
async def announce(title: str, sub: str = "") -> None:
    overlay.banner(title, sub)


# ==========================================
# 6. GUI
# ==========================================
MIN_PLAYERS, MAX_PLAYERS, START_LIVES = 2, 20, 3

players: list[dict] = [
    {"id": uuid.uuid4().hex, "name": f"Spieler {i + 1}", "points": 0, "lives": START_LIVES}
    for i in range(2)
]
active_player_idx = 0


def set_points(p: dict, value) -> None:
    """Übernimmt manuelle Eingaben; ein leeres Feld (None) überschreibt die Punkte NICHT mit 0."""
    if value is None:
        return
    p["points"] = min(MAX_POINTS, float(value))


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
            inputs[p["id"]] = ui.number(label=p["name"], value=0, min=0, max=MAX_POINTS, step=0.5, format="%g") \
                .props("dense outlined dark").classes("w-full")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Abbrechen", on_click=lambda: dlg.submit(None)).props("flat").classes("btn-ghost")
            ui.button("Übernehmen", on_click=lambda: dlg.submit(
                {pid: min(MAX_POINTS, float(n.value or 0)) for pid, n in inputs.items()})).props("unelevated").classes("btn-main")
    result = await dlg
    dlg.delete()
    return result


@ui.page("/")
async def index():
    ui.add_css(Style.CSS)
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
                        await announce(f"Hose: {holder['name']}", cards_str)
                    else:
                        await announce("Hose in der Mitte", cards_str)

                async def capture_for_active():
                    global active_player_idx
                    cards, score, info, hose = ai_state.snapshot
                    cards = list(cards)
                    if len(cards) != 3 or score is None:
                        ui.notify("Es müssen genau 3 Karten erkannt werden!", type="warning")
                        return
                    if not players:
                        return
                    parsed = [parse_card(c) for c in cards]
                    cards_str = ", ".join(f"{c[0]} {c[1]}" for c in parsed)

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
                    )

                capture_btn = ui.button("Karten übernehmen", icon="check", on_click=capture_for_active) \
                    .props("unelevated dense").classes("btn-main")
                capture_btn.disable()

            # Status-Sync (Overlay selbst wird im Kamera-Thread gezeichnet)
            def sync_status():
                status.set_text(ai_state.cam_status)
                cards, score, info, hose = ai_state.snapshot
                n = len(cards)
                if n == 3 and score is not None:
                    parsed = [parse_card(c) for c in cards]
                    cards_txt = ", ".join(f"{c[0]} {c[1]}" for c in parsed)
                    if hose:
                        ai_status_lbl.set_text(f"Hose erkannt – {info} [{cards_txt}]")
                    else:
                        ai_status_lbl.set_text(f"Erkannt: {score:g} Pkt – {info} [{cards_txt}]")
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
                                ui.number(value=p["points"], min=0, max=MAX_POINTS, step=0.5, format="%g",
                                          on_change=lambda e, p=p: set_points(p, e.value)) \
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
                        await announce(p["name"], "verliert ein Leben")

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
                        )
                    else:
                        await announce(
                            f"{loser_names} -1 Leben",
                            f"Niedrigste Punkte: {worst['points']:g} Pkt",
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