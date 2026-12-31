"""The delivered NBA message: Spanish, Bogota time, favourite first. The sender escapes it."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime, time, timedelta

from alttez.nba.predict import PlannedPrediction, PredictionRun
from alttez.nba.store import GradedSummary
from alttez.reports.locale_es import BOGOTA, clock, long_date
from alttez.reports.nba_digest import DigestInput

# Bogota time of the next message (cron "17 21 * * *"): earlier games tomorrow are announced today.
NEXT_MESSAGE_TIME = time(16, 17)

TEAM_NAMES = {
    1: "Atlanta", 2: "Boston", 3: "New Orleans", 4: "Chicago", 5: "Cleveland", 6: "Dallas",
    7: "Denver", 8: "Detroit", 9: "Golden State", 10: "Houston", 11: "Indiana", 12: "LA Clippers",
    13: "LA Lakers", 14: "Miami", 15: "Milwaukee", 16: "Minnesota", 17: "Brooklyn", 18: "New York",
    19: "Orlando", 20: "Philadelphia", 21: "Phoenix", 22: "Portland", 23: "Sacramento",
    24: "San Antonio", 25: "Oklahoma City", 26: "Utah", 27: "Washington", 28: "Toronto",
    29: "Memphis", 30: "Charlotte",
}

LEGEND = (
    "Muy alta: gana 8 a 9 de cada 10. Alta: 3 de cada 4. Media: 6 de cada 10. "
    "Muy parejo: casi moneda al aire."
)
SOURCE = "Datos: sportsdataverse/hoopR-nba-data (CC BY 4.0)."


def _header(now: datetime) -> str:
    return f"ALTTEZ NBA · {long_date(now.astimezone(BOGOTA).date())}"


def _games(count: int) -> str:
    return f"{count} partido{'' if count == 1 else 's'}"


def confidence_label(percent: int) -> str:
    if percent >= 80:
        return "muy alta"
    if percent >= 70:
        return "alta"
    if percent >= 55:
        return "confianza media"
    return "muy parejo"


def _game_lines(games: Iterable[PlannedPrediction], *, unlined_seen: bool) -> list[str]:
    lines = []
    for planned in games:
        row = planned.row
        home, away = TEAM_NAMES[row.home_team_id], TEAM_NAMES[row.away_team_id]
        home_favoured = row.p_home_served >= 0.5
        percent = round(100 * (row.p_home_served if home_favoured else 1 - row.p_home_served))
        matchup = f"{home} {percent} % vs {away}" if home_favoured else f"{away} {percent} % en {home}"
        note = ""
        if row.p_home_market is None:
            note = " (sin línea)" if unlined_seen else " (sin línea de mercado)"
            unlined_seen = True
        lines.append(f"{clock(row.tipoff_utc)}  {matchup} · {confidence_label(percent)}{note}")
    return lines


def slate(
    run: PredictionRun, now: datetime
) -> tuple[list[PlannedPrediction], list[PlannedPrediction], list[PlannedPrediction]]:
    """Today's games, tomorrow's games before the next message, and all of tomorrow's, by Bogota date."""
    today = now.astimezone(BOGOTA).date()
    tomorrow = today + timedelta(days=1)
    starts = [(planned, planned.row.tipoff_utc.astimezone(BOGOTA)) for planned in run.predictions]
    todays = [planned for planned, start in starts if start.date() == today]
    tomorrows = [(planned, start) for planned, start in starts if start.date() == tomorrow]
    early = [planned for planned, start in tomorrows if start.time() < NEXT_MESSAGE_TIME]
    return todays, early, [planned for planned, _ in tomorrows]


def _schedule_sections(run: PredictionRun, now: datetime) -> list[str]:
    todays, early, tomorrows = slate(run, now)

    if todays:
        sections = [[f"Hoy, {_games(len(todays))} (hora de Bogotá)", *_game_lines(todays, unlined_seen=False)]]
        if early:
            seen = any(planned.row.p_home_market is None for planned in todays)
            sections.append(["Mañana temprano", *_game_lines(early, unlined_seen=seen)])
    elif tomorrows:
        no_games = "Hoy no hay partidos con pronóstico por empezar." if run.skipped else "Hoy no hay partidos por empezar."
        sections = [
            [no_games],
            [f"Mañana, {_games(len(tomorrows))} (hora de Bogotá)", *_game_lines(tomorrows, unlined_seen=False)],
        ]
    else:
        line = (
            "No hay partidos con pronóstico hoy ni mañana."
            if run.skipped else "No hay partidos por empezar hoy ni mañana."
        )
        sections = [[line]]
    return ["\n".join(section) for section in sections]


def record_line(summary: GradedSummary) -> str:
    if summary.n == 0:
        return "Todavía no hay pronósticos calificados."
    hits = summary.served_hits()
    line = f"Acertó {hits} de {summary.n} ({round(100 * hits / summary.n)} %)."
    if summary.n_market == 0:
        return line
    served, market = summary.served_hits(market_games_only=True), summary.market_hits()
    comparison = ", igual que el mercado" if served == market else f"; el mercado acertó {market}"
    return f"{line} Con línea de mercado {served} de {summary.n_market}{comparison}."


def note_lines(digest: DigestInput) -> list[str]:
    """Skipped games and stale data: what the reader must know beyond the games listed."""
    run = digest.run
    notes = []
    if run.skipped:
        notes.append(f"Sin pronóstico: {_games(len(run.skipped))} (pretemporada o sin historial).")
    if digest.used_cache:
        notes.append(
            f"Aviso: no se pudieron actualizar los datos; resultados hasta el {long_date(run.newest_completed)}."
        )
    return notes


def build_nba_message(digest: DigestInput, *, now: datetime) -> str:
    blocks = [_header(now), *_schedule_sections(digest.run, now)]
    if notes := note_lines(digest):
        blocks.append("\n".join(notes))
    record = [] if digest.summary is None else [record_line(digest.summary)]
    blocks.append("\n".join([*record, LEGEND]))
    blocks.append(SOURCE)
    return "\n\n".join(blocks)


def build_stale_message(newest_completed: date, *, now: datetime) -> str:
    return (
        f"{_header(now)}\n\nHoy no hay pronósticos: los resultados de la fuente están atrasados "
        f"(el último es del {long_date(newest_completed)}). Se vuelve a intentar mañana."
    )


def build_error_message(*, now: datetime) -> str:
    return (
        f"{_header(now)}\n\nHoy no hay pronósticos: falló la consulta de los datos o de la base de datos. "
        "Se vuelve a intentar mañana."
    )
