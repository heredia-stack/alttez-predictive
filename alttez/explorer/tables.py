"""Tables over the snapshot frames: calibration, Brier by period, draw rate and a team's Elo timeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alttez.evaluation.paired import paired_bootstrap_diff, reliability_table
from alttez.explorer.streaks import (
    DATE_COLUMN,
    ID_COLUMN,
    brier_losses,
    complete,
    model_probabilities,
)
from alttez.snapshot import CLASSES, NBA, SOCCER

_PERIOD_COLUMN = {SOCCER: "year", NBA: "season"}
_WILSON_Z = 1.959963984540054


def wilson_interval(n: np.ndarray, freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wilson 95% interval of a proportion; NaN where ``n`` is 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        z2 = _WILSON_Z**2
        denominator = 1 + z2 / n
        center = (freq + z2 / (2 * n)) / denominator
        half = _WILSON_Z * np.sqrt(freq * (1 - freq) / n + z2 / (4 * n**2)) / denominator
    return np.clip(center - half, 0, 1), np.clip(center + half, 0, 1)


def calibration_table(
    frame: pd.DataFrame, dataset: str, model_id: str, *, outcome: str = "H", n_bins: int = 10
) -> pd.DataFrame:
    """Reliability bins with a Wilson 95% interval on each observed frequency.

    Soccer calibrates the probability of ``outcome``; NBA calibrates the home win and ignores it.
    """
    probs = model_probabilities(frame, dataset, model_id)
    keep = complete(probs)
    rows, probs = frame[keep], probs[keep]
    if dataset == SOCCER:
        if outcome not in CLASSES:
            raise ValueError(f"unknown outcome {outcome!r}; valid outcomes: {', '.join(CLASSES)}")
        p, y = probs[:, CLASSES.index(outcome)], rows["outcome"].to_numpy() == outcome
    else:
        p, y = probs, rows["home_win"].to_numpy()
    table = reliability_table(p, y.astype(int), n_bins=n_bins)
    table["freq_low"], table["freq_high"] = wilson_interval(table["n"].to_numpy(float), table["freq"].to_numpy())
    return table


def brier_by_period(
    frame: pd.DataFrame, dataset: str, model_id: str, baseline_id: str, *, n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Mean Brier of a model and a baseline per year or season, with a paired block-bootstrap interval.

    Only games both models priced count. ``diff`` is model minus baseline, so negative favours the
    model; games on the same date resample together, as the pipeline does.
    """
    model = model_probabilities(frame, dataset, model_id)
    baseline = model_probabilities(frame, dataset, baseline_id)
    keep = complete(model) & complete(baseline)
    rows = frame[keep]
    loss_model = brier_losses(rows, dataset, model[keep])
    loss_baseline = brier_losses(rows, dataset, baseline[keep])
    periods = rows[_PERIOD_COLUMN[dataset]].to_numpy()
    dates = rows[DATE_COLUMN[dataset]].to_numpy()
    out = []
    for period in np.unique(periods):
        mask = periods == period
        diff = paired_bootstrap_diff(
            loss_model[mask], loss_baseline[mask], n_boot=n_boot, seed=seed, block_ids=dates[mask]
        )
        out.append(
            {
                "period": int(period),
                "n": int(mask.sum()),
                "brier_model": float(loss_model[mask].mean()),
                "brier_baseline": float(loss_baseline[mask].mean()),
                "diff": diff.mean_diff,
                "ci_low": diff.ci_low,
                "ci_high": diff.ci_high,
            }
        )
    return pd.DataFrame(
        out, columns=["period", "n", "brier_model", "brier_baseline", "diff", "ci_low", "ci_high"]
    )


def _require_soccer(frame: pd.DataFrame) -> None:
    if ID_COLUMN[SOCCER] not in frame.columns:
        raise ValueError("this table is for the soccer frame; the NBA has no draws or match Elo")


def draw_rate_table(frame: pd.DataFrame, model_id: str) -> pd.DataFrame:
    """Per year, the draw probability the model gave on average and the share of matches drawn."""
    _require_soccer(frame)
    probs = model_probabilities(frame, SOCCER, model_id)
    keep = complete(probs)
    rows = pd.DataFrame(
        {
            "period": frame["year"].to_numpy()[keep],
            "predicted_draw": probs[keep, CLASSES.index("D")],
            "observed_draw": frame["outcome"].to_numpy()[keep] == "D",
        }
    )
    table = rows.groupby("period").agg(
        n=("observed_draw", "size"), predicted_draw=("predicted_draw", "mean"), observed_draw=("observed_draw", "mean")
    )
    return table.reset_index()[["period", "n", "predicted_draw", "observed_draw"]]


def elo_timeline(frame: pd.DataFrame, team: str) -> pd.DataFrame:
    """Every match of ``team`` in date order: its Elo before kickoff, the opponent and the result for it."""
    _require_soccer(frame)
    sides = (("home_team", "away_team", "elo_home_before", "H"), ("away_team", "home_team", "elo_away_before", "A"))
    outcome = frame["outcome"].to_numpy()
    parts = []
    for own, other, elo, win in sides:
        mine = frame[own].to_numpy() == team
        parts.append(
            pd.DataFrame(
                {
                    "match_id": frame[ID_COLUMN[SOCCER]].to_numpy()[mine],
                    "date": frame["date"].to_numpy()[mine],
                    "elo_before": frame[elo].to_numpy()[mine],
                    "opponent": frame[other].to_numpy()[mine],
                    "result": np.select([outcome[mine] == win, outcome[mine] == "D"], ["W", "D"], "L"),
                }
            )
        )
    timeline = pd.concat(parts).sort_values(["date", "match_id"], kind="stable", ignore_index=True)
    if timeline.empty:
        raise ValueError(f"unknown team {team!r}; it plays no match in this frame")
    return timeline[["date", "elo_before", "opponent", "result"]]
