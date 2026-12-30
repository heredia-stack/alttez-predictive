"""One presentation model of an NBA digest, shared by every delivery format.

The Telegram text, the image card and the HTML report all read this view, so the numbers,
the headline and the plain-language explanations cannot drift apart between formats.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from alttez.nba.data import ATTRIBUTION
from alttez.nba.store import GradedSummary
from alttez.reports.nba_digest import (
    MIN_GAMES_FOR_INTERVAL,
    DigestInput,
    diff_verdict,
    served_vs_market_diff,
)

DISAGREEMENT_POINTS = 3.0
COIN_FLIP_BRIER = 0.25

TEAM_NAMES = {
    "ATL": "Atlanta Hawks",
    "BKN": "Brooklyn Nets",
    "BOS": "Boston Celtics",
    "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls",
    "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",
    "GS": "Golden State Warriors",
    "HOU": "Houston Rockets",
    "IND": "Indiana Pacers",
    "LAC": "LA Clippers",
    "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves",
    "NO": "New Orleans Pelicans",
    "NY": "New York Knicks",
    "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers",
    "SA": "San Antonio Spurs",
    "SAC": "Sacramento Kings",
    "TOR": "Toronto Raptors",
    "UTAH": "Utah Jazz",
    "WSH": "Washington Wizards",
}

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

BRIER_EXPLAINER = (
    "Brier score measures how far stated probabilities were from what happened. "
    "0 is perfect and 0.25 is what saying 50% every time would score. Lower is better."
)
MARKET_EXPLAINER = "The market probability is the betting line turned into a chance of winning."
ACCURACY_EXPLAINER = "Right means the side the model put above 50% won the game."


def team_name(abbreviation: str) -> str:
    return TEAM_NAMES.get(abbreviation, abbreviation)


def long_date(day: date) -> str:
    return f"{_WEEKDAYS[day.weekday()]} {day.day} {_MONTHS[day.month - 1]} {day.year}"


def short_date(day: date) -> str:
    return f"{_WEEKDAYS[day.weekday()][:3]} {day.day} {_MONTHS[day.month - 1][:3]}"


def pct(p: float, digits: int = 1) -> str:
    return f"{100 * p:.{digits}f}%"


def pct_whole(p: float) -> str:
    return f"{round(100 * p)}%"


@dataclass(frozen=True, slots=True)
class GameView:
    game_id: int
    away_abbreviation: str
    home_abbreviation: str
    tipoff: datetime
    p_home: float
    p_market: float | None

    @property
    def away(self) -> str:
        return team_name(self.away_abbreviation)

    @property
    def home(self) -> str:
        return team_name(self.home_abbreviation)

    @property
    def day(self) -> date:
        return self.tipoff.date()

    @property
    def clock(self) -> str:
        return f"{self.tipoff:%H:%M} UTC"

    @property
    def gap_points(self) -> float | None:
        return None if self.p_market is None else 100 * (self.p_home - self.p_market)

    @property
    def disagrees(self) -> bool:
        gap = self.gap_points
        return gap is not None and abs(gap) >= DISAGREEMENT_POINTS

    @property
    def favorite(self) -> str:
        return self.home if self.p_home >= 0.5 else self.away

    @property
    def underdog(self) -> str:
        return self.away if self.p_home >= 0.5 else self.home

    @property
    def favorite_probability(self) -> float:
        return max(self.p_home, 1 - self.p_home)

    @property
    def explainer(self) -> str:
        wins = round(100 * self.favorite_probability)
        return (
            f"{pct(self.favorite_probability)} for {self.favorite} means that if this game were played 100 times, "
            f"{self.favorite} would win about {wins} of them."
        )

    @property
    def gap_sentence(self) -> str:
        """How the model compares with the market on this game, for the home side."""
        gap = self.gap_points
        if gap is None or self.p_market is None:
            return f"No betting line yet for {self.home}."
        if abs(gap) < 0.05:
            return f"The model and the market give {self.home} the same chance."
        direction = "higher" if gap > 0 else "lower"
        return f"The model has {self.home} {abs(gap):.1f} points {direction} than the market."


@dataclass(frozen=True, slots=True)
class SkippedView:
    label: str
    reason: str


@dataclass(frozen=True, slots=True)
class UpgradeView:
    n: int
    elo_brier: float
    blend_brier: float


@dataclass(frozen=True, slots=True)
class IntervalView:
    mean: float
    low: float
    high: float
    verdict: str

    @property
    def sentence(self) -> str:
        if self.verdict == "served better":
            return "The model is ahead of the market by more than chance alone would explain."
        if self.verdict == "market better":
            return "The market is ahead of the model by more than chance alone would explain."
        return "No significant difference: the gap is inside what chance alone could produce, so neither is proven better."


@dataclass(frozen=True, slots=True)
class ScoreboardView:
    n: int
    served_brier: float
    served_accuracy: float
    n_market: int
    served_brier_market: float
    served_accuracy_market: float
    market_brier: float
    market_accuracy: float
    upgrade: UpgradeView | None
    interval: IntervalView | None

    @property
    def interval_pending(self) -> bool:
        return 0 < self.n_market < MIN_GAMES_FOR_INTERVAL

    @property
    def sentence(self) -> str:
        if self.n == 0:
            return "No finished games are graded yet."
        if self.n_market == 0:
            return f"After {self.n} finished games the model scores {self.served_brier:.4f}. None had a market line to compare."
        text = (
            f"On the {self.n_market} finished games that had a market line, the model scores "
            f"{self.served_brier_market:.4f} and the market {self.market_brier:.4f}."
        )
        if self.interval is not None:
            return f"{text} {self.interval.sentence}"
        return f"{text} The comparison interval needs {MIN_GAMES_FOR_INTERVAL} such games."


def _scoreboard(summary: GradedSummary) -> ScoreboardView:
    nan = float("nan")
    if summary.n == 0:
        return ScoreboardView(0, nan, nan, 0, nan, nan, nan, nan, None, None)
    upgrade = None
    if summary.upgraded_pairs:
        pairs = summary.upgraded_pairs
        upgrade = UpgradeView(
            len(pairs),
            float(np.mean([elo.brier for elo, _ in pairs])),
            float(np.mean([blend.brier for _, blend in pairs])),
        )
    if summary.n_market == 0:
        return ScoreboardView(
            summary.n, summary.served_brier(), summary.served_accuracy(), 0, nan, nan, nan, nan, upgrade, None
        )
    interval = None
    if summary.n_market >= MIN_GAMES_FOR_INTERVAL:
        diff = served_vs_market_diff(summary)
        interval = IntervalView(diff.mean_diff, diff.ci_low, diff.ci_high, diff_verdict(diff))
    return ScoreboardView(
        summary.n,
        summary.served_brier(),
        summary.served_accuracy(),
        summary.n_market,
        summary.served_brier(market_games_only=True),
        summary.served_accuracy(market_games_only=True),
        summary.market_brier(),
        summary.market_accuracy(),
        upgrade,
        interval,
    )


@dataclass(frozen=True, slots=True)
class DigestView:
    today: date
    games: tuple[GameView, ...]
    skipped: tuple[SkippedView, ...]
    scoreboard: ScoreboardView | None
    notes: tuple[str, ...]
    unresolved: int
    graded_this_run: int
    data_note: str | None

    @property
    def attribution(self) -> str:
        return ATTRIBUTION

    @property
    def lined(self) -> tuple[GameView, ...]:
        return tuple(g for g in self.games if g.p_market is not None)

    @property
    def disagreements(self) -> tuple[GameView, ...]:
        return tuple(sorted((g for g in self.lined if g.disagrees), key=lambda g: -abs(g.gap_points or 0.0)))

    @property
    def biggest_gap(self) -> GameView | None:
        return max(self.lined, key=lambda g: abs(g.gap_points or 0.0), default=None)

    @property
    def strongest(self) -> tuple[GameView, ...]:
        return tuple(sorted(self.games, key=lambda g: -g.favorite_probability)[:3])

    @property
    def by_day(self) -> tuple[tuple[date, tuple[GameView, ...]], ...]:
        days: dict[date, list[GameView]] = {}
        for game in self.games:
            days.setdefault(game.day, []).append(game)
        return tuple((day, tuple(days[day])) for day in sorted(days))

    @property
    def headline(self) -> str:
        if not self.games:
            return "No NBA games to predict today"
        lined = self.lined
        if not lined:
            return f"{len(self.games)} games ahead, none with a betting line yet"
        disagreements = self.disagreements
        if not disagreements:
            return (
                f"The model agrees with the market on all {len(lined)} games that have a line"
                if len(lined) > 1
                else "The model agrees with the market on the one game that has a line"
            )
        return f"The model disagrees with the market on {len(disagreements)} of {len(lined)} games that have a line"

    @property
    def subhead(self) -> str:
        if not self.games:
            return "The scoreboard below keeps counting the games already finished."
        gap_game = self.disagreements[0] if self.disagreements else self.biggest_gap
        if gap_game is None:
            return "Every forecast below comes from the rating model alone."
        gap = abs(gap_game.gap_points or 0.0)
        if gap_game.disagrees:
            return f"Biggest gap: {gap_game.home}, {gap:.1f} points {'above' if (gap_game.gap_points or 0) > 0 else 'below'} the market."
        return f"The largest gap is {gap:.1f} points, on {gap_game.home}."

    @property
    def coverage_sentence(self) -> str:
        n, k = len(self.games), len(self.lined)
        if n == 0:
            return "No games are scheduled in the window."
        if k == 0:
            return "No game has a betting line yet, so there is nothing to compare."
        if k == n:
            return f"All {n} games have a betting line to compare with."
        return f"{k} of {n} games have a betting line to compare with."


def _game_view(planned) -> GameView:
    row = planned.row
    return GameView(
        game_id=row.game_id,
        away_abbreviation=planned.away_abbreviation,
        home_abbreviation=planned.home_abbreviation,
        tipoff=row.tipoff_utc,
        p_home=row.p_home_served,
        p_market=row.p_home_market,
    )


def _skipped_label(matchup: str) -> str:
    away, sep, home = matchup.partition(" @ ")
    return f"{team_name(away)} at {team_name(home)}" if sep else matchup


def build_view(digest: DigestInput) -> DigestView:
    run = digest.run
    games: Sequence = run.predictions if run is not None else ()
    skipped = run.skipped if run is not None else ()
    return DigestView(
        today=digest.today,
        games=tuple(sorted((_game_view(p) for p in games), key=lambda g: g.tipoff)),
        skipped=tuple(SkippedView(_skipped_label(s.matchup), s.reason) for s in skipped),
        scoreboard=_scoreboard(digest.summary) if digest.summary is not None else None,
        notes=tuple(digest.notes),
        unresolved=digest.unresolved,
        graded_this_run=digest.graded_this_run,
        data_note=None
        if run is None
        else (
            f"Ratings use every game through {run.newest_completed}, fitted on seasons "
            f"{run.train_seasons[0]}-{run.train_seasons[1]} ({run.n_lined_train} games with a line)."
        ),
    )
