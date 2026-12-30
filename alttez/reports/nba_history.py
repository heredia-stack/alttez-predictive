"""What happened on earlier games, read from the committed walk-forward snapshot.

The served policy is the blend when a game had a line and Elo with Platt scaling when not, and a
favorite's record is read from the model that serves the game.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alttez.nba.store import ServedModel
from alttez.snapshot import NBA, read_snapshot

BAND_EDGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
MIN_BAND_GAMES = 50
WIDE_GAP = 0.15
FLOAT_SLACK = 1e-9
_COLUMN = {ServedModel.BLEND: "p_blend", ServedModel.ELO_PLATT: "p_elo_platt"}


@dataclass(frozen=True, slots=True)
class Band:
    """Earlier games the model gave a side ``low`` to ``high``, and how often that side won."""

    low: float
    high: float
    n: int
    hit: float


@dataclass(frozen=True, slots=True)
class History:
    first_year: int
    last_year: int
    n: int
    hit: float
    lined_n: int
    model_hit: float
    market_hit: float
    wide_n: int
    wide_market_closer: float
    bands: dict[ServedModel, tuple[Band, ...]]

    def band(self, served_model: ServedModel, p_home: float) -> Band | None:
        """The record of favorites this confident; ``None`` when too few games back it."""
        band = self.bands[served_model][int(_band_index(max(p_home, 1 - p_home)))]
        return band if band.n >= MIN_BAND_GAMES else None


def _band_index(confidence: float | np.ndarray) -> np.ndarray:
    return np.searchsorted(BAND_EDGES[1:-1], np.asarray(confidence) + FLOAT_SLACK, side="right")


def _bands(p_home: np.ndarray, home_win: np.ndarray) -> tuple[Band, ...]:
    index = _band_index(np.maximum(p_home, 1 - p_home))
    hit = (p_home >= 0.5) == home_win
    bands = []
    for i, (low, high) in enumerate(zip(BAND_EDGES[:-1], BAND_EDGES[1:], strict=True)):
        inside = index == i
        bands.append(Band(low, high, int(inside.sum()), float(hit[inside].mean()) if inside.any() else float("nan")))
    return tuple(bands)


def load_history(snapshot_dir: Path) -> History:
    frame = read_snapshot(snapshot_dir).frames[NBA]
    home_win = frame["home_win"].to_numpy(bool)
    lined = frame["has_line"].to_numpy(bool)
    p = {model: frame[column].to_numpy(float) for model, column in _COLUMN.items()}
    elo, blend = p[ServedModel.ELO_PLATT], p[ServedModel.BLEND]
    market = frame["p_market"].to_numpy(float)

    served_hit = (np.where(lined, blend, elo) >= 0.5) == home_win
    wide = lined & (np.abs(elo - market) >= WIDE_GAP - FLOAT_SLACK)
    market_closer = np.abs(market - home_win) < np.abs(elo - home_win)
    return History(
        # A season is named by the year it ends in, so the first one started the year before.
        first_year=int(frame["season"].min()) - 1,
        last_year=int(frame["season"].max()),
        n=len(frame),
        hit=float(served_hit.mean()),
        lined_n=int(lined.sum()),
        model_hit=float(served_hit[lined].mean()),
        market_hit=float(((market >= 0.5) == home_win)[lined].mean()),
        wide_n=int(wide.sum()),
        wide_market_closer=float(market_closer[wide].mean()),
        bands={
            ServedModel.BLEND: _bands(blend[lined], home_win[lined]),
            ServedModel.ELO_PLATT: _bands(elo, home_win),
        },
    )
