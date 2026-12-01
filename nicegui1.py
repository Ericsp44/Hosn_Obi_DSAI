from nicegui import ui

import Style
import video_pipeline
from video_pipeline import AVAILABLE_CAMERAS, ai_state, overlay

from game_logic import (
    Game, MAX_PLAYERS, MAX_POINTS, MIN_PLAYERS, START_LIVES,
    calculate_score, format_cards,
)

video_pipeline.setup(calculate_score)

game = Game(player_count=2)


# ==========================================
# MELDUNGEN (NUR BANNER IM KAMERABILD)
# ==========================================
async def announce(title: str, sub: str = "") -> None:
    overlay.banner(title, sub)


# ==========================================
# DIALOGE
# ==========================================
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


# ==========================================
# GUI
# ==========================================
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
                    alive = game.alive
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
                    game.apply_hose(holder, others, values)
                    board.refresh()
                    overlay.pulse()
                    if holder is not None:
                        await announce(f"Hose: {holder['name']}", cards_str)
                    else:
                        await announce("Hose in der Mitte", cards_str)

                async def capture_for_active():
                    cards, score, info, hose = ai_state.snapshot
                    cards = list(cards)
                    if len(cards) != 3 or score is None:
                        ui.notify("Es müssen genau 3 Karten erkannt werden!", type="warning")
                        return
                    if not game.players:
                        return
                    cards_str = format_cards(cards)

                    if hose:
                        await handle_hose(cards_str)
                        return

                    p = game.record_score(score)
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
                    cards_txt = format_cards(cards)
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
                    game.normalize_active()
                    count.set_text(f"{len(game.players)} / {MAX_PLAYERS}")
                    with ui.scroll_area().classes("w-full").style("height:min(56vh,560px)"):
                        for idx, p in enumerate(game.players):
                            out = p["lives"] <= 0
                            is_active = (idx == game.active_idx) and not out
                            row_cls = "prow" + (" out" if out else "") + (" active" if is_active else "")

                            def select_player(i=idx):
                                game.select(i)
                                board.refresh()

                            with ui.element("div").classes(row_cls):
                                ui.button(icon="play_arrow" if is_active else "radio_button_unchecked",
                                          on_click=select_player) \
                                    .props("flat round dense size=sm") \
                                    .style("color: var(--accent)" if is_active else "color: var(--mute)")
                                ui.input(value=p["name"], on_change=lambda e, p=p: p.update(name=e.value)) \
                                    .props("dense borderless dark").classes("font-medium")
                                ui.number(value=p["points"], min=0, max=MAX_POINTS, step=0.5, format="%g",
                                          on_change=lambda e, p=p: game.set_points(p, e.value)) \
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
                        if not game.add_player():
                            ui.notify(f"Maximal {MAX_PLAYERS} Spieler", type="warning")
                            return
                        board.refresh()

                    def remove(p):
                        if not game.remove_player(p):
                            ui.notify(f"Mindestens {MIN_PLAYERS} Spieler", type="warning")
                            return
                        board.refresh()

                    async def lose_life(p):
                        game.lose_life(p)
                        board.refresh()
                        await announce(p["name"], "verliert ein Leben")

                    ui.button("Spieler", icon="add", on_click=add).props("flat dense").classes("btn-ghost")

            with ui.row().classes("w-full gap-2"):
                async def evaluate():
                    result = game.evaluate()
                    if result is None:
                        return
                    board.refresh()

                    if result.game_over:
                        overlay.pulse()
                        await announce(
                            f"Sieg: {result.winner_name}!",
                            f"{result.loser_names} ist ausgeschieden · Spiel beendet",
                        )
                        return

                    if result.is_hose_round:
                        await announce(
                            "Hosn obi!",
                            f"{result.best['name']} (31) · {result.loser_names} -1 Leben",
                        )
                    else:
                        await announce(
                            f"{result.loser_names} -1 Leben",
                            f"Niedrigste Punkte: {result.worst['points']:g} Pkt",
                        )

                def new_round():
                    game.new_round()
                    board.refresh()
                    overlay.pulse()

                def reset():
                    game.reset()
                    board.refresh()

                ui.button("Runde auswerten", on_click=evaluate).props("unelevated").classes("btn-main flex-1")
                ui.button("Neue Runde", on_click=new_round).props("flat").classes("btn-ghost")
                ui.button("Reset", on_click=reset).props("flat").classes("btn-ghost")


ui.run(title="Hosn Obi", dark=True, reload=False, port=8080)