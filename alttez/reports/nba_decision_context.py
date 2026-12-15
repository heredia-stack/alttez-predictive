"""How far to trust each NBA call: the evidence behind today's digest, read from the walk-forward snapshot.

Everything here is a pure function of a :class:`~alttez.snapshot.Snapshot` and a
:class:`~alttez.reports.nba_digest.DigestInput`. The snapshot holds the probability every model gave
every earlier game, so each claim shows its game count and any claim resting on fewer than
``MIN_BAND_GAMES`` games says "too few games to say".

Two readings of "the model" meet here, on purpose. A call is placed in a confidence band by the
probability the digest serves (the blend when a line exists, Elo with Platt scaling when not), and
judged against the earlier games of that same model. The model-versus-market record is Elo with
Platt scaling against the market, because the blend already contains the market.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from alttez.evaluation.paired import brier_binary_per_game
from alttez.explorer.streaks import complete, hit_series, model_probabilities
from alttez.explorer.tables import wilson_interval
from alttez.nba.store import ServedModel
from alttez.reports.nba_digest import DigestInput
from alttez.reports.nba_view import DISAGREEMENT_POINTS, pct_whole, team_name
from alttez.snapshot import NBA, Snapshot

BAND_EDGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
MIN_BAND_GAMES = 50
DISAGREEMENT_THRESHOLD = DISAGREEMENT_POINTS / 100
COIN_FLIP_BELOW = 0.55
HIGH_CONFIDENCE = 0.80
FLOAT_SLACK = 1e-12

ELO_MODEL = "p_elo_platt"
MARKET_MODEL = "p_market"
SERVED_MODEL_IDS = {ServedModel.BLEND: "p_blend", ServedModel.ELO_PLATT: ELO_MODEL}
NO_STRONG_CALLS = "No strong calls today"


def band_index(confidence: float | np.ndarray) -> int | np.ndarray:
    """Band of a favored-side probability: lower edge included, ``1.0`` in the last band."""
    return np.searchsorted(BAND_EDGES[1:-1], confidence, side="right")


def favorite_confidence(p_home: float) -> float:
    return max(p_home, 1 - p_home)


def _whole(value: float) -> str:
    return f"{round(100 * value)}%"


@dataclass(frozen=True, slots=True)
class ConfidenceBand:
    """How often the favored side won among earlier games the model gave ``low`` to ``high``.

    ``hit_rate`` and the interval are NaN when ``n`` is 0.
    """

    low: float
    high: float
    n: int
    hit_rate: float
    ci_low: float
    ci_high: float
    model_id: str

    @property
    def enough(self) -> bool:
        return self.n >= MIN_BAND_GAMES

    @property
    def label(self) -> str:
        return f"{round(100 * self.low)} to {round(100 * self.high)}%"


@dataclass(frozen=True, slots=True)
class DisagreementRecord:
    """Earlier lined games where Elo with Platt scaling and the market differed by ``threshold`` or more."""

    threshold: float
    n: int
    market_closer_share: float
    brier_model: float
    brier_market: float

    @property
    def enough(self) -> bool:
        return self.n >= MIN_BAND_GAMES

    @property
    def model_closer_share(self) -> float:
        return 1 - self.market_closer_share

    @property
    def points(self) -> str:
        return f"{100 * self.threshold:.0f} points"

    @property
    def short_sentence(self) -> str:
        if not self.enough:
            return f"there are too few earlier games with a gap this size to say who is usually right ({self.n})"
        return f"in {self.n:,} earlier games with a gap this size the market was closer {_whole(self.market_closer_share)} of the time"

    @property
    def sentence(self) -> str:
        if not self.enough:
            return f"When the model and the market differed by {self.points} or more, there are too few earlier games to say who was right ({self.n})."
        return (
            f"When the model and the market differed by {self.points} or more ({self.n:,} earlier games), "
            f"the market was closer to the result in {_whole(self.market_closer_share)} of them and the model in "
            f"{_whole(self.model_closer_share)}. Brier score: market {self.brier_market:.4f}, model {self.brier_model:.4f} (lower is better)."
        )


@dataclass(frozen=True, slots=True)
class NoLineCost:
    """Brier of Elo with Platt scaling and of the market on the earlier games that had a line."""

    brier_elo_platt: float
    brier_market: float
    n: int

    @property
    def sentence(self) -> str:
        if not self.n:
            return "No earlier game has a line to measure the cost of having none."
        return (
            f"The cost of having no line: on {self.n:,} earlier games that had one, the Elo-only model scored a "
            f"Brier of {self.brier_elo_platt:.4f} against {self.brier_market:.4f} for the market (lower is better)."
        )


@dataclass(frozen=True, slots=True)
class GameReading:
    """One of today's games read against the snapshot. ``p_home`` is the served probability."""

    game_id: int
    away_abbreviation: str
    home_abbreviation: str
    served_model: ServedModel
    p_home: float
    p_home_elo: float
    p_home_market: float | None
    band: ConfidenceBand

    @property
    def away(self) -> str:
        return team_name(self.away_abbreviation)

    @property
    def home(self) -> str:
        return team_name(self.home_abbreviation)

    @property
    def confidence(self) -> float:
        return favorite_confidence(self.p_home)

    @property
    def favorite(self) -> str:
        return self.home if self.p_home >= 0.5 else self.away

    @property
    def favorite_abbreviation(self) -> str:
        return self.home_abbreviation if self.p_home >= 0.5 else self.away_abbreviation

    @property
    def coin_flip(self) -> bool:
        return self.confidence < COIN_FLIP_BELOW - FLOAT_SLACK

    @property
    def no_line(self) -> bool:
        return self.p_home_market is None

    @property
    def market_gap(self) -> float | None:
        """Home probability of Elo with Platt scaling minus the market's, in points."""
        return None if self.p_home_market is None else 100 * (self.p_home_elo - self.p_home_market)

    @property
    def disagrees(self) -> bool:
        gap = self.market_gap
        return gap is not None and abs(gap) / 100 >= DISAGREEMENT_THRESHOLD - FLOAT_SLACK

    @property
    def call(self) -> str:
        return f"{self.favorite} {pct_whole(self.confidence)}"

    @property
    def record_clause(self) -> str:
        band = self.band
        if not band.enough:
            return f"only {band.n} earlier games where the model gave a side {band.label}, too few games to say how often that side wins"
        return (
            f"in {band.n:,} earlier games where the model gave a side {band.label}, "
            f"that side won {_whole(band.hit_rate)} ({round(100 * band.ci_low)} to {_whole(band.ci_high)})"
        )

    @property
    def short_record(self) -> str:
        band = self.band
        if not band.enough:
            return f"too few games to say ({band.n})"
        return f"{band.label} calls won {_whole(band.hit_rate)} of {band.n:,} games"

    @property
    def trust_sentence(self) -> str:
        return f"{self.call}: {self.record_clause}"

    @property
    def gap_sentence(self) -> str:
        gap = self.market_gap
        if gap is None or self.p_home_market is None:
            return f"{self.away} at {self.home}: no betting line, so the model is alone."
        return (
            f"{self.away} at {self.home}: the model gives {self.home} {pct_whole(self.p_home_elo)}, "
            f"the market {pct_whole(self.p_home_market)} ({abs(gap):.1f} points {'above' if gap > 0 else 'below'})."
        )


class HeadlineRule(NamedTuple):
    name: str
    pick: Callable[[Sequence[GameReading]], GameReading | None]
    say: Callable[[GameReading, Sequence[GameReading], DisagreementRecord], str]


def _widest_disagreement(readings: Sequence[GameReading]) -> GameReading | None:
    return max((r for r in readings if r.disagrees), key=lambda r: abs(r.market_gap or 0.0), default=None)


def _most_confident(readings: Sequence[GameReading]) -> GameReading | None:
    return max((r for r in readings if r.confidence >= HIGH_CONFIDENCE - FLOAT_SLACK), key=lambda r: r.confidence, default=None)


def _say_disagreement(reading: GameReading, readings: Sequence[GameReading], record: DisagreementRecord) -> str:
    count = sum(r.disagrees for r in readings)
    scope = f"on {reading.away} at {reading.home}" if count == 1 else f"on {count} games, most on {reading.away} at {reading.home}"
    return f"The model and the market differ {scope}; {record.short_sentence}"


def _say_confident(reading: GameReading, readings: Sequence[GameReading], record: DisagreementRecord) -> str:
    return reading.trust_sentence


HEADLINE_RULES = (
    HeadlineRule("disagreement with a record", _widest_disagreement, _say_disagreement),
    HeadlineRule("high-confidence call with its band record", _most_confident, _say_confident),
)


def choose_headline(readings: Sequence[GameReading], record: DisagreementRecord) -> str:
    for rule in HEADLINE_RULES:
        picked = rule.pick(readings)
        if picked is not None:
            return rule.say(picked, readings, record)
    return NO_STRONG_CALLS


@dataclass(frozen=True, slots=True)
class DecisionContext:
    bands: tuple[ConfidenceBand, ...]
    disagreement: DisagreementRecord
    no_line_cost: NoLineCost
    per_game: tuple[GameReading, ...]
    headline: str

    def bands_for(self, model_id: str) -> tuple[ConfidenceBand, ...]:
        return tuple(b for b in self.bands if b.model_id == model_id)

    def reading(self, game_id: int) -> GameReading | None:
        return next((r for r in self.per_game if r.game_id == game_id), None)

    @property
    def strongest(self) -> tuple[GameReading, ...]:
        return tuple(sorted(self.per_game, key=lambda r: -r.confidence)[:3])

    @property
    def disagreements(self) -> tuple[GameReading, ...]:
        return tuple(sorted((r for r in self.per_game if r.disagrees), key=lambda r: -abs(r.market_gap or 0.0)))

    @property
    def coin_flips(self) -> tuple[GameReading, ...]:
        return tuple(r for r in self.per_game if r.coin_flip)

    @property
    def no_line(self) -> tuple[GameReading, ...]:
        return tuple(r for r in self.per_game if r.no_line)

    @property
    def strongest_groups(self) -> tuple[tuple[GameReading, ...], ...]:
        """The strongest calls, consecutive ones in the same band together so the band's record is said once."""
        groups: list[list[GameReading]] = []
        for reading in self.strongest:
            if groups and _band_key(groups[-1][-1]) == _band_key(reading):
                groups[-1].append(reading)
            else:
                groups.append([reading])
        return tuple(tuple(group) for group in groups)

    @property
    def agreement_sentence(self) -> str | None:
        """What today's lack of a disagreement means; ``None`` with no games or with a disagreement to show."""
        if not self.per_game or self.disagreements:
            return None
        if len(self.no_line) == len(self.per_game):
            return "No game has a betting line yet, so there is nothing to compare."
        points = f"{100 * DISAGREEMENT_THRESHOLD:.0f} points"
        return f"No game today differs from the market by {points} or more, so the model gives no second opinion."

    @property
    def coin_flip_sentence(self) -> str | None:
        if not self.per_game:
            return None
        flips = len(self.coin_flips)
        limit = f"{100 * COIN_FLIP_BELOW:.0f}%"
        if not flips:
            return f"No game today is close to a coin flip (a favored side under {limit})."
        return f"{flips} of {len(self.per_game)} games are close to a coin flip (the favored side is under {limit}). The model has no edge on them."

    @property
    def no_line_sentence(self) -> str | None:
        if not self.no_line:
            return None
        return f"{len(self.no_line)} of {len(self.per_game)} games have no betting line, so the model is alone on them."


def _band_key(reading: GameReading) -> tuple[str, float]:
    return SERVED_MODEL_IDS[reading.served_model], reading.band.low


def group_record(group: Sequence[GameReading]) -> str:
    """The record of the band a group of calls shares, as one sentence."""
    clause = group[0].record_clause
    if len(group) == 1:
        return clause[0].upper() + clause[1:] + "."
    return f"These calls share a band: {clause}."


def confidence_bands(frame: pd.DataFrame, model_id: str) -> tuple[ConfidenceBand, ...]:
    """The five bands of one model over the snapshot games it priced."""
    series = hit_series(frame, NBA, model_id)
    index = band_index(series["confidence"].to_numpy())
    hits = series["hit"].to_numpy()
    n = np.bincount(index, minlength=len(BAND_EDGES) - 1)
    wins = np.bincount(index, weights=hits, minlength=len(BAND_EDGES) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = wins / n
    low, high = wilson_interval(n.astype(float), rate)
    return tuple(
        ConfidenceBand(BAND_EDGES[i], BAND_EDGES[i + 1], int(n[i]), float(rate[i]), float(low[i]), float(high[i]), model_id)
        for i in range(len(BAND_EDGES) - 1)
    )


def _lined(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elo with Platt scaling, the market and the home result on the games both priced."""
    elo = model_probabilities(frame, NBA, ELO_MODEL)
    market = model_probabilities(frame, NBA, MARKET_MODEL)
    keep = complete(elo) & complete(market)
    return elo[keep], market[keep], frame["home_win"].to_numpy(float)[keep]


def disagreement_record(frame: pd.DataFrame, threshold: float = DISAGREEMENT_THRESHOLD) -> DisagreementRecord:
    elo, market, home_win = _lined(frame)
    far = np.abs(elo - market) >= threshold - FLOAT_SLACK
    elo, market, home_win = elo[far], market[far], home_win[far]
    if not len(elo):
        return DisagreementRecord(threshold, 0, float("nan"), float("nan"), float("nan"))
    loss_model = brier_binary_per_game(elo, home_win)
    loss_market = brier_binary_per_game(market, home_win)
    return DisagreementRecord(
        threshold,
        len(elo),
        float((np.abs(market - home_win) < np.abs(elo - home_win)).mean()),
        float(loss_model.mean()),
        float(loss_market.mean()),
    )


def no_line_cost(frame: pd.DataFrame) -> NoLineCost:
    elo, market, home_win = _lined(frame)
    if not len(elo):
        return NoLineCost(float("nan"), float("nan"), 0)
    return NoLineCost(
        float(brier_binary_per_game(elo, home_win).mean()), float(brier_binary_per_game(market, home_win).mean()), len(elo)
    )


def _reading(planned, bands: dict[str, tuple[ConfidenceBand, ...]]) -> GameReading:
    row = planned.row
    model_id = SERVED_MODEL_IDS[row.served_model]
    return GameReading(
        game_id=row.game_id,
        away_abbreviation=planned.away_abbreviation,
        home_abbreviation=planned.home_abbreviation,
        served_model=row.served_model,
        p_home=row.p_home_served,
        p_home_elo=row.p_home_elo,
        p_home_market=row.p_home_market,
        band=bands[model_id][int(band_index(favorite_confidence(row.p_home_served)))],
    )


def build_decision_context(snapshot: Snapshot, digest: DigestInput) -> DecisionContext:
    frame = snapshot.frames[NBA]
    bands = {model_id: confidence_bands(frame, model_id) for model_id in SERVED_MODEL_IDS.values()}
    predictions = sorted(digest.run.predictions, key=lambda p: (p.row.tipoff_utc, p.row.game_id)) if digest.run else []
    readings = tuple(_reading(p, bands) for p in predictions)
    record = disagreement_record(frame)
    return DecisionContext(
        bands=tuple(band for model_bands in bands.values() for band in model_bands),
        disagreement=record,
        no_line_cost=no_line_cost(frame),
        per_game=readings,
        headline=choose_headline(readings, record),
    )
