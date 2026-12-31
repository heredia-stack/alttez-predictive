import unittest
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

from alttez.nba import predict, store
from alttez.nba.store import PredictionStatus
from alttez.reports.nba_digest import DigestInput
from alttez.reports.nba_message import build_error_message, build_nba_message, build_stale_message
from tests.test_nba_store import TIPOFF, make_row

NOW = datetime(2026, 12, 28, 21, 17, tzinfo=UTC)


def utc(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


def game(game_id, home, away, p_home, tipoff, *, lined=False):
    row = make_row(
        game_id, p_served=p_home, market=0.65 if lined else None, home_team_id=home, away_team_id=away,
        tipoff_utc=tipoff, game_date=date(2026, 12, 28),
    )
    return predict.PlannedPrediction(row, "XXX", "YYY", 2027)


def graded(game_id, p_served, market, home_win):
    row = make_row(game_id, p_served=p_served, market=market, game_date=date(2026, 10, 1) + timedelta(days=game_id))
    grade = store.grade_outcome(p_served, 105 if home_win else 95, 100)
    return replace(
        row, status=PredictionStatus.GRADED, home_score=grade.home_score, away_score=grade.away_score,
        home_win=grade.home_win, brier=grade.brier, graded_at=TIPOFF,
    )


def message(*games, rows=(), summary=True, skipped=0, used_cache=False, now=NOW):
    run = predict.PredictionRun(
        predictions=games,
        skipped=tuple(predict.SkippedGame(i, "A @ B", "no rating") for i in range(skipped)),
        newest_completed=date(2026, 12, 27),
        train_seasons=(1994, 2026),
        n_lined_train=100,
    )
    digest = DigestInput(
        today=now.date(), run=run, graded_this_run=0, unresolved=0,
        summary=store.summarise_graded(list(rows)) if summary else None, used_cache=used_cache,
    )
    return build_nba_message(digest, now=now)


class NbaMessageTests(unittest.TestCase):
    def test_approved_layout(self):
        text = message(
            game(1, 28, 3, 0.66, utc(29, 0, 30), lined=True),
            game(2, 2, 5, 0.86, utc(29, 1)),
            game(3, 21, 9, 0.71, utc(29, 2)),
            game(4, 7, 16, 0.52, utc(29, 3, 30)),
            rows=[graded(1, 0.8, 0.7, True), graded(2, 0.7, 0.6, False), graded(3, 0.6, None, True)],
        )
        self.assertEqual(
            text,
            """ALTTEZ NBA · lunes 28 de diciembre

Hoy, 4 partidos (hora de Bogotá)
7:30 p. m.  Toronto 66 % vs New Orleans · confianza media
8:00 p. m.  Boston 86 % vs Cleveland · muy alta (sin línea de mercado)
9:00 p. m.  Phoenix 71 % vs Golden State · alta (sin línea)
10:30 p. m.  Denver 52 % vs Minnesota · muy parejo (sin línea)

Acertó 2 de 3 (67 %). Con línea de mercado 1 de 2, igual que el mercado.
Muy alta: gana 8 a 9 de cada 10. Alta: 3 de cada 4. Media: 6 de cada 10. Muy parejo: casi moneda al aire.

Datos: sportsdataverse/hoopR-nba-data (CC BY 4.0).""",
        )

    def test_the_favourite_is_named_first_when_it_plays_away(self):
        text = message(game(1, 23, 20, 0.26, utc(29, 3), lined=True))
        self.assertIn("10:00 p. m.  Philadelphia 74 % en Sacramento · alta", text)

    def test_the_label_follows_the_rounded_percent(self):
        for p_home, expected in (
            (0.796, "80 % vs Boston · muy alta"),
            (0.794, "79 % vs Boston · alta"),
            (0.696, "70 % vs Boston · alta"),
            (0.694, "69 % vs Boston · confianza media"),
            (0.546, "55 % vs Boston · confianza media"),
            (0.544, "54 % vs Boston · muy parejo"),
        ):
            with self.subTest(p_home=p_home):
                self.assertIn(expected, message(game(1, 1, 2, p_home, utc(29, 0), lined=True)))

    def test_only_tomorrows_games_that_the_next_message_would_miss_are_announced(self):
        text = message(
            game(1, 1, 2, 0.6, utc(29, 0)),
            game(2, 3, 4, 0.6, utc(29, 17)),
            game(3, 5, 6, 0.6, utc(29, 21, 17)),
        )
        self.assertIn("Hoy, 1 partido (hora de Bogotá)\n7:00 p. m.  Atlanta", text)
        self.assertIn("\n\nMañana temprano\n12:00 p. m.  New Orleans 60 % vs Chicago · confianza media (sin línea)\n", text)
        self.assertNotIn("Cleveland", text)

    def test_with_no_game_today_all_of_tomorrows_are_listed(self):
        text = message(game(1, 1, 2, 0.6, utc(29, 17)), game(2, 3, 4, 0.6, utc(30, 1)))
        self.assertIn("Hoy no hay partidos por empezar.\n\nMañana, 2 partidos (hora de Bogotá)\n12:00 p. m.", text)
        self.assertIn("8:00 p. m.  New Orleans", text)
        self.assertNotIn("Hoy, ", text)

    def test_no_games_today_or_tomorrow(self):
        self.assertIn("\n\nNo hay partidos por empezar hoy ni mañana.\n\n", message())
    def test_skipped_games_distinguish_no_forecasts_from_no_games(self):
        no_skips = message()
        with_skips = message(skipped=1)

        self.assertIn("No hay partidos por empezar hoy ni mañana.", no_skips)
        self.assertIn("No hay partidos con pronóstico hoy ni mañana.", with_skips)
        self.assertIn("Hoy no hay partidos con pronóstico por empezar.", message(game(1, 1, 2, 0.6, utc(29, 17)), skipped=1))

    def test_the_record_line(self):
        self.assertIn("\nTodavía no hay pronósticos calificados.\n", message())
        unlined = message(rows=[graded(1, 0.8, None, True)])
        self.assertIn("\nAcertó 1 de 1 (100 %).\nMuy alta:", unlined)
        equal_hits = message(rows=[graded(1, 0.8, 0.4, True), graded(2, 0.7, 0.3, False)])
        self.assertIn("Con línea de mercado 1 de 2, igual que el mercado.", equal_hits)
        self.assertIn("Con línea de mercado 1 de 1; el mercado acertó 0.", message(rows=[graded(1, 0.8, 0.4, True)]))
        without_database = message(summary=False)
        self.assertNotIn("Acertó", without_database)
        self.assertNotIn("calificados", without_database)

    def test_skipped_games_and_a_cached_copy_are_announced(self):
        text = message(skipped=2, used_cache=True)
        self.assertIn(
            "Sin pronóstico: 2 partidos (pretemporada o sin historial).\n"
            "Aviso: no se pudieron actualizar los datos; resultados hasta el domingo 27 de diciembre.",
            text,
        )
        clean = message()
        self.assertNotIn("Sin pronóstico", clean)
        self.assertNotIn("Aviso", clean)

    def test_the_day_is_bogotas_not_utcs(self):
        late = datetime(2026, 12, 29, 2, 0, tzinfo=UTC)
        text = message(game(1, 1, 2, 0.6, utc(29, 3)), now=late)
        self.assertTrue(text.startswith("ALTTEZ NBA · lunes 28 de diciembre\n\nHoy, 1 partido "), text)

    def test_stale_and_error_notices(self):
        self.assertEqual(
            build_stale_message(date(2026, 12, 20), now=NOW),
            "ALTTEZ NBA · lunes 28 de diciembre\n\nHoy no hay pronósticos: los resultados de la fuente están "
            "atrasados (el último es del domingo 20 de diciembre). Se vuelve a intentar mañana.",
        )
        self.assertEqual(
            build_error_message(now=NOW),
            "ALTTEZ NBA · lunes 28 de diciembre\n\nHoy no hay pronósticos: falló la consulta de los datos o de la "
            "base de datos. Se vuelve a intentar mañana.",
        )


if __name__ == "__main__":
    unittest.main()
