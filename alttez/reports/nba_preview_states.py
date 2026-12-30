"""Digest inputs for previewing the NBA delivery formats without a database or network.

``today`` reproduces the real digest of 2026-12-15. Its scoreboard is made of synthetic graded
games (``assets/nba_preview_graded.json``) built so the aggregate numbers equal that digest's.
``gapday`` is the same day with a line on the two games where the model alone is far from the market,
so the decision layer has a wide gap to flag.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from alttez.nba import predict, store
from alttez.nba.store import NbaPredictionRow, PredictionStatus, ServedModel
from alttez.reports.nba_digest import DigestInput

GRADED_ROWS = Path(__file__).resolve().parent / "assets" / "nba_preview_graded.json"
LAST_GRADED_DAY = date(2026, 12, 13)
MODEL_VERSION = "nba-elo-v1"
SYNTHETIC_GAME_ID_BASE = 10_000

ESPN_TEAM_IDS = {
    "ATL": 1, "BOS": 2, "NO": 3, "CHI": 4, "CLE": 5, "DAL": 6, "DEN": 7, "DET": 8, "GS": 9, "HOU": 10,
    "IND": 11, "LAC": 12, "LAL": 13, "MIA": 14, "MIL": 15, "MIN": 16, "BKN": 17, "NY": 18, "ORL": 19,
    "PHI": 20, "PHX": 21, "POR": 22, "SAC": 23, "SA": 24, "OKC": 25, "UTAH": 26, "WSH": 27, "TOR": 28,
    "MEM": 29, "CHA": 30,
}

# away, home, tip-off UTC, home win %, margin, market home win % and home line (None when no line yet)
TODAY_GAMES = (
    ("ATL", "PHX", "12-15 02:00", 54.6, -3.0, (54.7, -1.5)),
    ("MIN", "UTAH", "12-15 02:00", 33.0, -9.3, (33.1, 5.5)),
    ("NO", "LAL", "12-15 03:00", 71.7, 14.3, (72.5, -7.5)),
    ("SA", "CLE", "12-16 01:00", 25.1, -9.2, None),
    ("DEN", "POR", "12-16 04:00", 60.2, 2.8, None),
    ("WSH", "BOS", "12-17 00:00", 88.2, 15.5, None),
    ("LAC", "CHA", "12-17 00:00", 58.1, 2.1, None),
    ("PHX", "DET", "12-17 00:00", 71.7, 6.9, None),
    ("GS", "IND", "12-17 00:00", 51.7, 0.0, None),
    ("CLE", "ORL", "12-17 00:00", 74.5, 8.0, None),
    ("DAL", "BKN", "12-17 00:30", 39.1, -4.0, None),
    ("SA", "TOR", "12-17 00:30", 39.2, -4.0, None),
    ("UTAH", "CHI", "12-17 01:00", 62.0, 3.4, None),
    ("MIA", "MEM", "12-17 01:00", 51.7, 0.0, None),
    ("NY", "NO", "12-17 01:00", 31.5, -6.7, None),
    ("SAC", "OKC", "12-17 01:00", 84.4, 12.9, None),
    ("MIL", "HOU", "12-17 01:30", 87.5, 15.0, None),
    ("LAL", "MIN", "12-17 02:30", 58.8, 2.3, None),
)

EDGE_GAMES = (
    ("DEN", "OKC", "12-16 00:00", 38.4, -3.9, (44.2, 2.5)),
    ("BOS", "NY", "12-16 00:30", 63.9, 5.2, (62.8, -4.5)),
    ("MIA", "ORL", "12-16 01:00", 47.0, -0.8, None),
    ("DAL", "HOU", "12-16 01:30", 57.1, 2.0, (57.6, -2.0)),
    ("GS", "SAC", "12-16 02:00", 49.3, -0.5, (49.0, 0.5)),
)

# The two real games of 2026-12-15 where the model alone is far from the market. The site shows them without a line;
# here they carry one, and the served probability is the market's, as the blend is in the snapshot.
GAP_GAMES = (
    ("SA", "CLE", "12-16 01:00", 25.1, -9.2, (36.0, 4.0), 36.0),
    ("DEN", "POR", "12-16 04:00", 60.2, 2.8, (45.3, 1.5), 45.3),
)
GAPDAY_GAMES = (*TODAY_GAMES[:3], *GAP_GAMES, *(TODAY_GAMES[i] for i in (5, 6, 7, 8, 9, 15)))


def _tipoff(stamp: str, year: int = 2026) -> datetime:
    month_day, clock = stamp.split()
    month, day = (int(p) for p in month_day.split("-"))
    hour, minute = (int(p) for p in clock.split(":"))
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _prediction(game_id: int, spec: tuple, created_at: datetime) -> predict.PlannedPrediction:
    away, home, stamp, p_home, margin, market, *served = spec
    tipoff = _tipoff(stamp)
    row = NbaPredictionRow(
        game_id=game_id,
        game_date=tipoff.date(),
        tipoff_utc=tipoff,
        home_team_id=ESPN_TEAM_IDS[home],
        away_team_id=ESPN_TEAM_IDS[away],
        model_version=MODEL_VERSION,
        served_model=ServedModel.BLEND if market else ServedModel.ELO_PLATT,
        p_home_elo=p_home / 100,
        p_home_market=market[0] / 100 if market else None,
        p_home_served=served[0] / 100 if served else p_home / 100,
        expected_margin=margin,
        market_spread=0.0 - market[1] if market else None,
        market_total=221.5 if market else None,
        market_source="espn:DraftKings" if market else None,
        created_at=created_at,
    )
    return predict.PlannedPrediction(row, home, away)


def _graded(game_id: int, day: date, p_served: float, p_market: float | None, p_elo: float, home_win: bool) -> NbaPredictionRow:
    tipoff = datetime(day.year, day.month, day.day, 23, 0, tzinfo=UTC)
    row = NbaPredictionRow(
        game_id=game_id,
        game_date=day,
        tipoff_utc=tipoff,
        home_team_id=1,
        away_team_id=2,
        model_version=MODEL_VERSION,
        served_model=ServedModel.BLEND if p_market is not None else ServedModel.ELO_PLATT,
        p_home_elo=p_elo,
        p_home_market=p_market,
        p_home_served=p_served,
        expected_margin=0.0,
        market_spread=None,
        market_total=None,
        market_source="espn:DraftKings" if p_market is not None else None,
        created_at=tipoff - timedelta(hours=6),
    )
    grade = store.grade_outcome(p_served, 110 if home_win else 100, 100 if home_win else 110)
    return replace(
        row,
        status=PredictionStatus.GRADED,
        home_score=grade.home_score,
        away_score=grade.away_score,
        home_win=grade.home_win,
        brier=grade.brier,
        graded_at=tipoff + timedelta(hours=3),
    )


def graded_history() -> list[NbaPredictionRow]:
    """148 graded games: 146 with a market line, 114 of them first predicted by Elo+Platt alone."""
    raw = json.loads(GRADED_ROWS.read_text(encoding="utf-8"))["rows"]
    last_offset = max(r[0] for r in raw)
    rows: list[NbaPredictionRow] = []
    for i, (offset, p_served, p_market, home_win, p_elo) in enumerate(raw):
        game_id = SYNTHETIC_GAME_ID_BASE + i
        day = LAST_GRADED_DAY - timedelta(days=last_offset - offset)
        blend = _graded(game_id, day, p_served, p_market, p_served, bool(home_win))
        rows.append(blend)
        if p_elo is not None:
            elo = _graded(game_id, day, p_elo, None, p_elo, bool(home_win))
            rows.append(replace(elo, created_at=blend.created_at - timedelta(hours=12)))
    return rows


def today_digest() -> DigestInput:
    created = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
    run = predict.PredictionRun(
        predictions=tuple(_prediction(1000 + i, spec, created) for i, spec in enumerate(TODAY_GAMES)),
        skipped=(),
        newest_completed=LAST_GRADED_DAY,
        train_seasons=(1994, 2026),
        n_lined_train=7936,
    )
    return DigestInput(
        today=date(2026, 12, 15), run=run, graded_this_run=0, unresolved=11, summary=store.summarise_graded(graded_history()),
        notes=("stored 13 new, 0 upgraded to the blend after a line appeared, 5 already present, 0 past tipoff",),
    )


def empty_digest() -> DigestInput:
    run = predict.PredictionRun((), (), date(2027, 2, 12), (1994, 2027), 8021)
    return DigestInput(
        today=date(2027, 2, 16), run=run, graded_this_run=0, unresolved=0, summary=store.summarise_graded(graded_history())
    )


def edge_digest() -> DigestInput:
    created = datetime(2026, 12, 15, 18, 0, tzinfo=UTC)
    run = predict.PredictionRun(
        predictions=tuple(_prediction(2000 + i, spec, created) for i, spec in enumerate(EDGE_GAMES)),
        skipped=(predict.SkippedGame(2999, "TOR @ WSH", "no rating for team id(s) [99]"),),
        newest_completed=date(2026, 12, 14),
        train_seasons=(1994, 2026),
        n_lined_train=7936,
    )
    early = [r for r in graded_history() if r.game_id < SYNTHETIC_GAME_ID_BASE + 22]
    return DigestInput(
        today=date(2026, 12, 16), run=run, graded_this_run=3, unresolved=2, summary=store.summarise_graded(early),
        notes=("data refresh failed, using cached copy: connection timed out",),
    )


def gapday_digest() -> DigestInput:
    base = today_digest()
    created = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
    run = replace(base.run, predictions=tuple(_prediction(3000 + i, spec, created) for i, spec in enumerate(GAPDAY_GAMES)))
    return replace(base, run=run)


STATES = {"today": today_digest, "empty": empty_digest, "edge": edge_digest, "gapday": gapday_digest}
