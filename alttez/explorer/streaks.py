"""Runs and streaks over the snapshot frames: model hits and misses, team results, rolling Brier.

Every function is pure: it takes a frame from :class:`alttez.snapshot.Snapshot`, the dataset
name (``"soccer"`` or ``"nba"``) and, where a model is involved, its manifest id. The helpers
at the top (``check_dataset``, ``model_probabilities``, ``complete``, ``brier_losses``) are
shared with :mod:`alttez.explorer.tables`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alttez.evaluation.paired import brier_1x2_per_game, brier_binary_per_game
from alttez.snapshot import _FIXED_COLUMNS, CLASSES, DATASET_IDS, NBA, SOCCER, model_columns

DATE_COLUMN = {SOCCER: "date", NBA: "game_date"}
ID_COLUMN = {SOCCER: "match_id", NBA: "game_id"}
_CHUNK_CELLS = 4_000_000


@dataclass(frozen=True, slots=True)
class ChanceBand:
    """Longest-run band of a calibrated model, and how often chance alone reaches the observed run."""

    hit_low: int
    hit_high: int
    miss_low: int
    miss_high: int
    p_hit: float
    p_miss: float
    n_sim: int
    seed: int


def check_dataset(dataset: str) -> None:
    if dataset not in DATASET_IDS:
        raise ValueError(f"unknown dataset {dataset!r}; valid datasets: {', '.join(DATASET_IDS)}")


def model_ids(frame: pd.DataFrame, dataset: str) -> tuple[str, ...]:
    """Model ids whose probability columns are in ``frame``, in column order."""
    check_dataset(dataset)
    fixed = {column.name for column in _FIXED_COLUMNS[dataset]}
    extra = [name for name in frame.columns if name not in fixed]
    if dataset == NBA:
        return tuple(extra)
    candidates = dict.fromkeys(name[:-2] for name in extra if name[-2:] in {f"_{cls}" for cls in CLASSES})
    return tuple(model for model in candidates if all(c in frame.columns for c in model_columns(dataset, model)))


def model_probabilities(frame: pd.DataFrame, dataset: str, model_id: str) -> np.ndarray:
    """Probabilities of one model, NaN where it has none: shape ``(n, 3)`` for soccer, ``(n,)`` for NBA."""
    valid = model_ids(frame, dataset)
    if model_id not in valid:
        raise ValueError(f"unknown model_id {model_id!r} for {dataset}; valid model ids: {', '.join(valid)}")
    probs = frame[list(model_columns(dataset, model_id))].to_numpy(float)
    return probs if dataset == SOCCER else probs[:, 0]


def complete(probs: np.ndarray) -> np.ndarray:
    """Mask of the rows where the model has all its probabilities."""
    return ~np.isnan(probs.reshape(len(probs), -1)).any(axis=1)


def brier_losses(frame: pd.DataFrame, dataset: str, probs: np.ndarray) -> np.ndarray:
    """Per-game Brier of ``probs`` against the rows of ``frame`` (same length, no NaN)."""
    if not len(probs):
        return np.empty(0)
    if dataset == SOCCER:
        return brier_1x2_per_game(probs, frame["outcome"].to_numpy())
    return brier_binary_per_game(probs, frame["home_win"].to_numpy())


def hit_series(frame: pd.DataFrame, dataset: str, model_id: str) -> pd.DataFrame:
    """One row per game the model priced: ``date``, ``confidence`` of its pick, and whether the pick ``hit``."""
    probs = model_probabilities(frame, dataset, model_id)
    keep = complete(probs)
    rows, probs = frame[keep], probs[keep]
    if dataset == SOCCER:
        pick = np.argmax(probs, axis=1)
        confidence = probs[np.arange(len(probs)), pick]
        hit = np.asarray(CLASSES)[pick] == rows["outcome"].to_numpy()
    else:
        confidence = np.maximum(probs, 1 - probs)
        hit = (probs >= 0.5) == (rows["home_win"].to_numpy() == 1)
    return pd.DataFrame({"date": rows[DATE_COLUMN[dataset]].to_numpy(), "confidence": confidence, "hit": hit})


def _longest_runs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longest run of True and of False in each row of a 2-D boolean array, without a Python loop over rows."""
    if not x.shape[1]:
        zeros = np.zeros(len(x), dtype=np.int64)
        return zeros, zeros
    idx = np.arange(x.shape[1], dtype=np.int32)
    change = np.ones(x.shape, dtype=bool)
    change[:, 1:] = x[:, 1:] != x[:, :-1]
    run = idx - np.maximum.accumulate(np.where(change, idx, 0), axis=1) + 1
    return np.where(x, run, 0).max(axis=1), np.where(x, 0, run).max(axis=1)


def _flags(hits) -> np.ndarray:
    flags = np.asarray(hits, dtype=bool)
    if flags.ndim != 1:
        raise ValueError("hits must be a one-dimensional sequence")
    return flags


def longest_run(hits, value: bool) -> int:
    """Length of the longest stretch of consecutive entries equal to ``value``; 0 for an empty series."""
    flags = _flags(hits)
    longest_true, longest_false = _longest_runs(flags[None, :])
    return int((longest_true if value else longest_false)[0])


def current_run(hits) -> tuple[bool, int]:
    """The last entry and how many consecutive entries ending there equal it; ``(True, 0)`` when empty."""
    flags = _flags(hits)
    if not flags.size:
        return True, 0
    last = bool(flags[-1])
    differs = np.flatnonzero(flags != last)
    return last, int(flags.size - (differs[-1] + 1 if differs.size else 0))


def chance_band(
    confidences, observed_hit: int, observed_miss: int, *, n_sim: int = 2000, seed: int = 0, alpha: float = 0.10
) -> ChanceBand:
    """Simulate the model as calibrated: game ``i`` hits with probability ``confidences[i]``.

    The band is the ``alpha / 2`` and ``1 - alpha / 2`` percentiles of the longest hit run and of
    the longest miss run, rounded outward to whole games. ``p_hit`` and ``p_miss`` are the share
    of simulated series whose longest run reaches the observed one.
    """
    conf = np.asarray(confidences, dtype=float)
    if conf.ndim != 1 or not np.isfinite(conf).all() or ((conf < 0) | (conf > 1)).any():
        raise ValueError("confidences must be a one-dimensional vector of probabilities in [0, 1]")
    if n_sim < 1:
        raise ValueError("n_sim must be a positive integer")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    rng = np.random.default_rng(seed)
    rows_per_chunk = max(1, _CHUNK_CELLS // max(1, conf.size))
    longest_hit = np.empty(n_sim, dtype=np.int64)
    longest_miss = np.empty(n_sim, dtype=np.int64)
    for start in range(0, n_sim, rows_per_chunk):
        stop = min(start + rows_per_chunk, n_sim)
        hits = rng.random((stop - start, conf.size)) < conf
        longest_hit[start:stop], longest_miss[start:stop] = _longest_runs(hits)
    low, high = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return ChanceBand(
        hit_low=int(np.percentile(longest_hit, low, method="lower")),
        hit_high=int(np.percentile(longest_hit, high, method="higher")),
        miss_low=int(np.percentile(longest_miss, low, method="lower")),
        miss_high=int(np.percentile(longest_miss, high, method="higher")),
        p_hit=float((longest_hit >= observed_hit).mean()),
        p_miss=float((longest_miss >= observed_miss).mean()),
        n_sim=n_sim,
        seed=seed,
    )


def _run_lengths(values: np.ndarray, team_start: np.ndarray) -> np.ndarray:
    """Per row, the length of the run of equal ``values`` ending there, restarting at each team."""
    idx = np.arange(len(values))
    change = team_start.copy()
    change[1:] |= values[1:] != values[:-1]
    return idx - np.maximum.accumulate(np.where(change, idx, 0)) + 1


def team_runs(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Longest and current win, unbeaten and losing runs per team, games ordered by date then id."""
    check_dataset(dataset)
    ids = frame[ID_COLUMN[dataset]].to_numpy()
    dates = frame[DATE_COLUMN[dataset]].to_numpy()
    if dataset == SOCCER:
        outcome = frame["outcome"].to_numpy()
        home = np.select([outcome == "H", outcome == "D"], ["win", "draw"], "loss")
        away = np.select([outcome == "A", outcome == "D"], ["win", "draw"], "loss")
    else:
        home_won = frame["home_win"].to_numpy() == 1
        home, away = np.where(home_won, "win", "loss"), np.where(home_won, "loss", "win")
    games = pd.DataFrame(
        {
            "team": np.concatenate([frame["home_team"].to_numpy(), frame["away_team"].to_numpy()]),
            "date": np.tile(dates, 2),
            "id": np.tile(ids, 2),
            "kind": np.concatenate([home, away]),
        }
    ).sort_values(["team", "date", "id"], kind="stable", ignore_index=True)
    columns = ["team", "games", "longest_win", "longest_unbeaten", "longest_losing", "current_kind", "current_length"]
    if games.empty:
        return pd.DataFrame(columns=columns)
    team = games["team"].to_numpy()
    kind = games["kind"].to_numpy()
    start = np.ones(len(games), dtype=bool)
    start[1:] = team[1:] != team[:-1]
    first = np.flatnonzero(start)
    last = np.append(first[1:], len(games)) - 1
    longest = {
        name: np.maximum.reduceat(_run_lengths(flag, start) * flag, first)
        for name, flag in (("win", kind == "win"), ("unbeaten", kind != "loss"), ("losing", kind == "loss"))
    }
    return pd.DataFrame(
        {
            "team": team[first],
            "games": last - first + 1,
            "longest_win": longest["win"],
            "longest_unbeaten": longest["unbeaten"],
            "longest_losing": longest["losing"],
            "current_kind": kind[last],
            "current_length": _run_lengths(kind, start)[last],
        }
    )


def rolling_brier(frame: pd.DataFrame, dataset: str, model_id: str, window: int) -> pd.Series:
    """Mean per-game Brier over each run of ``window`` consecutive priced games, indexed by date."""
    if window < 1:
        raise ValueError("window must be a positive integer")
    probs = model_probabilities(frame, dataset, model_id)
    keep = complete(probs)
    rows, probs = frame[keep], probs[keep]
    losses = pd.Series(
        brier_losses(rows, dataset, probs),
        index=pd.DatetimeIndex(rows[DATE_COLUMN[dataset]].to_numpy(), name="date"),
        name="brier",
    )
    return losses.rolling(window).mean().iloc[window - 1 :]
