"""How each team arrives at a game: record, streak, last ten and previous game, from completed games."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from alttez.nba.data import SeasonType
from alttez.nba.predict import NbaInputs


@dataclass(frozen=True, slots=True)
class TeamForm:
    """``wins`` and ``losses`` are the regular season's; ``streak`` is negative for a losing one."""

    wins: int
    losses: int
    streak: int
    last10: tuple[bool, ...]
    previous_game: date | None


def team_form(inputs: NbaInputs, team_id: int, *, season: int, game_date: date, today: date) -> TeamForm | None:
    """The team's form before ``game_date``; ``None`` when its completed games lag the schedule.

    A game the schedule lists before ``today`` without a result would make the record, the
    streak and the rest wrong, so nothing is said. A game still to be played today counts as
    the previous game of a game tomorrow.
    """
    games = inputs.games
    played = games[
        ((games["home_id"] == team_id) | (games["away_id"] == team_id)) & (games["game_date"] < pd.Timestamp(game_date))
    ]
    last_completed = date.min if played.empty else played["game_date"].iloc[-1].date()
    mine = played[played["season"] == season]
    # A hole anywhere in this season counts, also one that a later result would hide.
    since = last_completed if mine.empty else mine["game_date"].iloc[0].date()
    known = set(mine["game_date"].dt.date)
    pending = [
        day for team, day in inputs.team_dates if team == team_id and since < day < game_date and day not in known
    ]
    if any(day < today for day in pending):
        return None
    counted = mine[~mine["game_id"].isin(inputs.cup_finals)]
    won = ((counted["home_score"] > counted["away_score"]) == (counted["home_id"] == team_id)).tolist()
    regular = [w for w, kind in zip(won, counted["season_type"], strict=True) if kind == SeasonType.REGULAR]
    streak = 0
    for result in reversed(won):
        if result != won[-1]:
            break
        streak += 1 if result else -1
    previous = max(pending, default=None if mine.empty else last_completed)
    return TeamForm(sum(regular), len(regular) - sum(regular), streak, tuple(won[-10:]), previous)
