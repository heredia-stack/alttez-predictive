import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
from PIL import Image

from alttez.nba import predict
from alttez.nba.form import TeamForm, team_form
from alttez.reports import nba_delivery, telegram_delivery
from alttez.reports.nba_digest import DigestInput
from alttez.reports.nba_history import load_history
from alttez.reports.nba_images import board_caption, build_board, render_board
from alttez.reports.nba_message import build_nba_message
from scripts import nba_daily
from tests.nba_synthetic import synthetic_games
from tests.test_nba_store import make_row

NOW = datetime(2026, 12, 30, 21, 17, tzinfo=UTC)
TODAY = date(2026, 12, 30)
EVENING = datetime(2026, 12, 31, 0, 0, tzinfo=UTC)
SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "snapshot"


def planned(game_id, *, p=0.7, market=0.65, home=None, away=None, tipoff=EVENING, game_date=TODAY):
    home = home or (game_id - 1) % 30 + 1
    row = make_row(
        game_id, p_served=p, market=market, home_team_id=home, away_team_id=away or home % 30 + 1,
        tipoff_utc=tipoff, game_date=game_date,
    )
    return predict.PlannedPrediction(row, "HOM", "AWY", 2027)


def digest_of(*games):
    run = predict.PredictionRun(games, (), date(2026, 12, 29), (1994, 2026), 100)
    return DigestInput(today=TODAY, run=run, graded_this_run=0, unresolved=0, summary=None)


def inputs_of(games=None, **overrides):
    if games is None:
        games = synthetic_games().iloc[0:0]
    return predict.NbaInputs(games=games, complete_seasons=(), scheduled_dates=(), **overrides)


def board_of(*games):
    return build_board(digest_of(*games), inputs_of(), SNAPSHOT, now=NOW)


class BoardTests(unittest.TestCase):
    def test_games_are_listed_from_the_clearest_to_the_closest_then_tomorrows_early_ones(self):
        early = planned(3, p=0.95, tipoff=datetime(2026, 12, 31, 18, 0, tzinfo=UTC), game_date=date(2026, 12, 31))
        late = planned(4, tipoff=datetime(2027, 1, 1, 0, 0, tzinfo=UTC), game_date=date(2026, 12, 31))
        board = board_of(planned(1, p=0.55), planned(2, p=0.2), early, late)
        self.assertEqual(
            [(m.favorite.percent, m.underdog.percent, m.tomorrow) for m in board.matchups],
            [(80, 20, False), (55, 45, False), (95, 5, True)],
        )
        self.assertIn("2 partidos hoy y 1 mañana temprano", board_caption(board))

    def test_a_game_without_a_line_has_no_market_line_or_wide_gap(self):
        (matchup,) = board_of(planned(1, market=None)).matchups
        self.assertEqual((matchup.market_percent, matchup.line, matchup.wide_gap), (None, None, False))

    def test_a_gap_of_fifteen_points_between_model_and_market_is_marked(self):
        wide, narrow = board_of(planned(1, p=0.9, market=0.9), planned(2, p=0.7, market=0.6)).matchups
        self.assertEqual((wide.wide_gap, narrow.wide_gap), (True, False))

    def test_a_day_without_games_today_has_no_board(self):
        tomorrow = planned(1, tipoff=EVENING + timedelta(days=1), game_date=date(2026, 12, 31))
        self.assertIsNone(board_of(tomorrow))
        self.assertIsNone(board_of())

    def test_fifteen_games_make_five_game_pages_and_the_trust_page_within_phone_proportions(self):
        games = [planned(i, p=0.5 + i / 40, market=None if i % 3 == 0 else 0.6) for i in range(1, 16)]
        pages = render_board(board_of(*games))
        self.assertEqual(len(pages), 6)
        for png in pages:
            with Image.open(io.BytesIO(png)) as image:
                self.assertEqual(image.width, 1080)
                self.assertLessEqual(image.height, 1.6 * image.width)

    def test_a_favorite_that_rounds_to_certainty_still_draws(self):
        self.assertEqual(len(render_board(board_of(planned(1, p=0.999)))), 2)

    def test_a_percent_rounded_up_to_a_band_edge_takes_that_bands_record(self):
        home, away = board_of(planned(1, p=0.696, market=None), planned(2, p=0.304, market=None)).matchups
        self.assertEqual([(m.favorite.percent, m.band.low) for m in (home, away)], [(70, 0.7), (70, 0.7)])

    def test_a_neutral_site_game_is_marked(self):
        (matchup,) = board_of(replace(planned(1), neutral=True)).matchups
        self.assertTrue(matchup.neutral)

    def test_history_counts_every_snapshot_game_once(self):
        history = load_history(SNAPSHOT)
        self.assertEqual(sum(b.n for b in history.bands["blend"]), history.lined_n)
        self.assertEqual(sum(b.n for b in history.bands["elo_platt"]), history.n)


class TeamFormTests(unittest.TestCase):
    def games(self, *results):
        """Team 1 at home on consecutive days from 1 December; ``True`` is a win."""
        rows = [
            {
                "game_id": i, "game_date": pd.Timestamp(2026, 12, i), "season": 2027, "season_type": 2,
                "home_id": 1, "away_id": 2, "home_score": 110 if won else 90, "away_score": 100,
            }
            for i, won in enumerate(results, start=1)
        ]
        return pd.DataFrame(rows)

    def form(self, inputs, game_date=date(2026, 12, 5), today=date(2026, 12, 5)):
        return team_form(inputs, 1, season=2027, game_date=game_date, today=today)

    def test_record_streak_and_previous_game(self):
        form = self.form(inputs_of(self.games(True, False, False)))
        self.assertEqual(form, TeamForm(1, 2, -2, (True, False, False), date(2026, 12, 3)))

    def test_the_cup_final_is_left_out_of_the_record_but_counts_for_rest(self):
        form = self.form(inputs_of(self.games(True, True, False), cup_finals=frozenset({3})))
        self.assertEqual((form.wins, form.losses, form.streak, form.previous_game), (2, 0, 2, date(2026, 12, 3)))

    def test_nothing_is_said_when_a_listed_game_has_no_result_yet(self):
        inputs = inputs_of(self.games(True), team_dates=frozenset({(1, date(2026, 12, 3))}))
        self.assertIsNone(self.form(inputs))

    def test_a_missing_result_is_not_hidden_by_a_later_one(self):
        games = self.games(True, True, False).drop(index=1)
        inputs = inputs_of(games, team_dates=frozenset({(1, date(2026, 12, 2))}))
        self.assertIsNone(self.form(inputs))

    def test_a_game_still_to_be_played_today_is_the_previous_game_of_tomorrows(self):
        inputs = inputs_of(self.games(True, True), team_dates=frozenset({(1, date(2026, 12, 4))}))
        form = self.form(inputs, today=date(2026, 12, 4))
        self.assertEqual((form.wins, form.previous_game), (2, date(2026, 12, 4)))

    def test_a_team_that_has_not_played_this_season_has_no_previous_game(self):
        games = self.games(True).assign(season=2026)
        self.assertEqual(self.form(inputs_of(games)), TeamForm(0, 0, 0, (), None))


class DeliveryTests(unittest.TestCase):
    """``main`` with Telegram faked at the sender: what reaches the reader and how the run ends."""

    def deliver(self, *games, photo=None, render_error=None):
        digest = digest_of(*games)
        message = build_nba_message(digest, now=NOW)
        build = lambda: build_board(digest, inputs_of(), SNAPSHOT, now=NOW)  # noqa: E731
        sent = []

        def send_photo(token, chat_id, png, caption=None):
            sent.append(caption)
            if isinstance(photo, Exception):
                raise photo
            return (False, "HTTP 500") if photo == len(sent) else (True, None)

        patches = [
            mock.patch.object(nba_daily, "run", return_value=(0, "log", message, build)),
            mock.patch.object(nba_daily, "deliver_digest", return_value=(True, None)),
            mock.patch.object(nba_delivery, "telegram_config", return_value=("token", "chat")),
            mock.patch.object(nba_delivery, "send_photo", side_effect=send_photo),
        ]
        if render_error:
            patches.append(mock.patch.object(nba_delivery, "render_board", side_effect=render_error))
        mocks = [p.start() for p in patches]
        self.addCleanup(mock.patch.stopall)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            code = nba_daily.main(["--deliver"])
        texts = [call.args[0] for call in mocks[1].call_args_list]
        mock.patch.stopall()
        return code, sent, texts, message, errors.getvalue()

    def test_images_replace_the_text_and_only_the_first_has_a_caption(self):
        code, sent, texts, _, _ = self.deliver(planned(1), planned(2, market=None))
        self.assertEqual((code, texts, len(sent)), (0, [], 2))
        self.assertIn("2 partidos hoy", sent[0])
        self.assertIn("hoopR-nba-data (CC BY 4.0)", sent[0])
        self.assertIsNone(sent[1])

    def test_a_drawing_failure_sends_the_text_and_fails_the_run(self):
        code, sent, texts, message, errors = self.deliver(planned(1), render_error=OSError("font missing"))
        self.assertEqual((code, sent, texts), (nba_daily.EXIT_IMAGES_FAILED, [], [message]))
        self.assertIn("OSError", errors)

    def test_an_unconfirmed_photo_sends_the_text_even_after_others_arrived(self):
        code, sent, texts, message, _ = self.deliver(planned(1), photo=2)
        self.assertEqual((code, len(sent), texts), (nba_daily.EXIT_IMAGES_FAILED, 2, [message]))

    def test_an_unexpected_sender_error_sends_the_text_without_leaking_the_token(self):
        code, _, texts, message, errors = self.deliver(planned(1), photo=ValueError("bad url /bottoken/sendPhoto"))
        self.assertEqual((code, texts), (nba_daily.EXIT_IMAGES_FAILED, [message]))
        self.assertNotIn("bottoken", errors)

    def test_a_photo_telegram_does_not_confirm_is_not_counted_as_sent(self):
        response = mock.MagicMock(status=200)
        response.__enter__.return_value = response
        response.read.return_value = b'{"ok":false}'
        with mock.patch.object(telegram_delivery.request, "urlopen", return_value=response):
            sent, _ = telegram_delivery.send_photo("token", "chat", b"png")
        self.assertFalse(sent)

    def test_a_day_without_games_sends_the_text_as_before(self):
        code, sent, texts, message, _ = self.deliver()
        self.assertEqual((code, sent, texts), (0, [], [message]))


if __name__ == "__main__":
    unittest.main()
