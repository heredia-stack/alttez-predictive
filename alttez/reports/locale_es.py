"""Spanish date and time wording in Bogota time. Stdlib only."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

# A fixed offset needs no tz database, which a bare Windows Python does not ship.
BOGOTA = timezone(timedelta(hours=-5), "America/Bogota")

_WEEKDAYS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
_MONTHS = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)


def long_date(day: date) -> str:
    return f"{_WEEKDAYS[day.weekday()]} {day.day} de {_MONTHS[day.month - 1]}"


def clock(moment: datetime) -> str:
    local = moment.astimezone(BOGOTA)
    return f"{local.hour % 12 or 12}:{local.minute:02d} {'a' if local.hour < 12 else 'p'}. m."
