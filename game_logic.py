"""Spiellogik für Hosn Obi – komplett ohne NiceGUI und ohne Kamera/Overlay.

Die GUI (nicegui1.py) ruft nur die Funktionen/Methoden hier auf und kümmert sich
selbst um Dialoge, Banner und Refresh.
"""
from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field

# ==========================================
# KONSTANTEN
# ==========================================
HOSE_POINTS = 31  # Punkte, die der Besitzer der Hose bekommt
MAX_POINTS = 31  # höchstmögliche Punktzahl
LOCH_POINTS = 0  # Punkte für ein Loch (3 verschiedene Farben) - bei Bedarf anpassen

MIN_PLAYERS, MAX_PLAYERS, START_LIVES = 2, 20, 3

CARD_VALUES = {
    "ass": 11, "as": 11, "sau": 11,
    "koenig": 10, "könig": 10,
    "dame": 10,
    "bube": 10,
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
    "dame": "Dame",
    "bube": "Bube",
    "zehn": "10", "zehner": "10", "10": "10",
    "neun": "9", "neuner": "9", "9": "9",
    "acht": "8", "achter": "8", "8": "8",
    "sieben": "7", "siebener": "7", "7": "7",
}


# ==========================================
# KARTEN & PUNKTE
# ==========================================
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


def format_cards(cards) -> str:
    """Karten als lesbarer Text, z. B. 'Herz Ass, Herz König, Herz Dame'."""
    return ", ".join(f"{c[0]} {c[1]}" for c in (parse_card(c) for c in cards))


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

    # 3 Karten einer Farbe mit Wert 31 (Ass + 2x 10er-Karte) = Hose
    if len(suits) == 1 and best_suit != "Unbekannt" and max_pts == 31:
        return HOSE_POINTS, f"Hose (31 in {best_suit})", True

    return max_pts, f"{best_suit} ({max_pts} Pkt)", False


# ==========================================
# SPIELZUSTAND
# ==========================================
def new_player(number: int) -> dict:
    return {"id": uuid.uuid4().hex, "name": f"Spieler {number}", "points": 0, "lives": START_LIVES}


@dataclass
class RoundResult:
    """Ergebnis von Game.evaluate() – die GUI entscheidet damit, welches Banner kommt."""
    best: dict
    worst: dict
    losers: list[dict] = field(default_factory=list)
    game_over: bool = False
    winner_name: str = ""

    @property
    def loser_names(self) -> str:
        return ", ".join(p["name"] for p in self.losers)

    @property
    def is_hose_round(self) -> bool:
        return self.best["points"] == 31


class Game:
    def __init__(self, player_count: int = 2):
        self.players: list[dict] = [new_player(i + 1) for i in range(player_count)]
        self.active_idx = 0

    # ---------- Abfragen ----------
    @property
    def alive(self) -> list[dict]:
        return [p for p in self.players if p["lives"] > 0]

    @property
    def active_player(self) -> dict | None:
        if not self.players:
            return None
        return self.players[self.active_idx % len(self.players)]

    def normalize_active(self) -> None:
        if self.players:
            self.active_idx %= len(self.players)

    def next_alive(self, start: int) -> int | None:
        for offset in range(1, len(self.players) + 1):
            nxt = (start + offset) % len(self.players)
            if self.players[nxt]["lives"] > 0:
                return nxt
        return None

    def _first_alive_idx(self) -> int | None:
        for i, p in enumerate(self.players):
            if p["lives"] > 0:
                return i
        return None

    # ---------- Spieler verwalten ----------
    def select(self, idx: int) -> None:
        self.active_idx = idx

    def add_player(self) -> bool:
        if len(self.players) >= MAX_PLAYERS:
            return False
        self.players.append(new_player(len(self.players) + 1))
        return True

    def remove_player(self, p: dict) -> bool:
        if len(self.players) <= MIN_PLAYERS:
            return False
        self.players.remove(p)
        return True

    @staticmethod
    def set_points(p: dict, value) -> None:
        """Übernimmt manuelle Eingaben; ein leeres Feld (None) überschreibt die Punkte NICHT mit 0."""
        if value is None:
            return
        p["points"] = min(MAX_POINTS, float(value))

    @staticmethod
    def lose_life(p: dict) -> None:
        p["lives"] = max(0, p["lives"] - 1)

    # ---------- Spielzüge ----------
    def record_score(self, score: float) -> dict | None:
        """Trägt die erkannten Punkte beim aktiven Spieler ein und rückt zum nächsten lebenden Spieler vor."""
        p = self.active_player
        if p is None:
            return None
        p["points"] = score
        nxt = self.next_alive(self.active_idx)
        if nxt is not None:
            self.active_idx = nxt
        return p

    def apply_hose(self, holder: dict | None, others: list[dict], values: dict) -> None:
        """Hose: Besitzer bekommt HOSE_POINTS, alle anderen ihre eingetragenen Punkte.
        holder=None bedeutet 'Hose in der Mitte'."""
        if holder is not None:
            holder["points"] = HOSE_POINTS
        for p in others:
            p["points"] = values.get(p["id"], 0)

    def evaluate(self) -> RoundResult | None:
        """Rundenwertung: Spieler mit den wenigsten Punkten verlieren je ein Leben."""
        alive = self.alive
        if not alive:
            return None

        best = max(alive, key=lambda p: p["points"])
        worst = min(alive, key=lambda p: p["points"])
        losers = [p for p in alive if p["points"] == worst["points"]]

        for loser in losers:
            self.lose_life(loser)

        result = RoundResult(best=best, worst=worst, losers=losers)

        remaining = self.alive
        if len(remaining) <= 1:
            result.game_over = True
            result.winner_name = remaining[0]["name"] if remaining else best["name"]
            return result

        # aktiver Spieler ausgeschieden -> ersten lebenden Spieler wählen
        if self.active_player["lives"] <= 0:
            idx = self._first_alive_idx()
            if idx is not None:
                self.active_idx = idx
        return result

    def new_round(self) -> None:
        for p in self.players:
            p["points"] = 0
        idx = self._first_alive_idx()
        if idx is not None:
            self.active_idx = idx

    def reset(self) -> None:
        for p in self.players:
            p.update(points=0, lives=START_LIVES)
        self.active_idx = 0