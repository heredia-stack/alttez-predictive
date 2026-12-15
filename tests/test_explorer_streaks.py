from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pandas as pd

from alttez.explorer import streaks
from alttez.explorer.streaks import (
    chance_band,
    current_run,
    hit_series,
    longest_run,
    rolling_brier,
    team_runs,
)

NAN = float("nan")


def soccer_frame(rows):
    """Rows of (date, home, away, outcome, (H, D, A) or None for a match the model did not price)."""
    probs = np.array([p if p is not None else (NAN, NAN, NAN) for *_, p in rows], dtype=float).reshape(-1, 3)
    return pd.DataFrame(
        {
            "match_id": np.arange(len(rows)),
            "date": pd.to_datetime([r[0] for r in rows]),
            "year": [int(r[0][:4]) for r in rows],
            "home_team": [r[1] for r in rows],
            "away_team": [r[2] for r in rows],
            "outcome": [r[3] for r in rows],
            "m_H": probs[:, 0],
            "m_D": probs[:, 1],
            "m_A": probs[:, 2],
        }
    )


def nba_frame(rows):
    """Rows of (date, home, away, home_win, p or None for a game without a line)."""
    return pd.DataFrame(
        {
            "game_id": np.arange(len(rows)),
            "game_date": pd.to_datetime([r[0] for r in rows]),
            "season": 2024,
            "home_team": [r[1] for r in rows],
            "away_team": [r[2] for r in rows],
            "home_win": [r[3] for r in rows],
            "p_m": [NAN if r[4] is None else r[4] for r in rows],
        }
    )


class HitSeriesTests(unittest.TestCase):
    def test_soccer_pick_is_largest_probability_and_ties_go_to_h_then_d_then_a(self):
        frame = soccer_frame(
            [
                ("2024-01-01", "a", "b", "H", (0.5, 0.3, 0.2)),
                ("2024-01-02", "a", "b", "H", (0.4, 0.4, 0.2)),
                ("2024-01-03", "a", "b", "D", (0.2, 0.4, 0.4)),
                ("2024-01-04", "a", "b", "A", (0.2, 0.3, 0.5)),
                ("2024-01-05", "a", "b", "H", (1 / 3, 1 / 3, 1 / 3)),
            ]
        )
        series = hit_series(frame, "soccer", "m")
        self.assertEqual(list(series.columns), ["date", "confidence", "hit"])
        self.assertEqual(series["hit"].tolist(), [True, True, True, True, True])
        np.testing.assert_allclose(series["confidence"], [0.5, 0.4, 0.4, 0.5, 1 / 3])
        misses = hit_series(frame.assign(outcome=["A", "D", "H", "H", "D"]), "soccer", "m")
        self.assertEqual(misses["hit"].tolist(), [False, False, False, False, False])

    def test_soccer_drops_unpriced_rows_and_keeps_frame_order(self):
        frame = soccer_frame(
            [
                ("2024-01-01", "a", "b", "H", (0.6, 0.2, 0.2)),
                ("2024-01-02", "a", "b", "H", None),
                ("2024-01-03", "a", "b", "A", (0.1, 0.2, 0.7)),
            ]
        )
        series = hit_series(frame, "soccer", "m")
        self.assertEqual(series["date"].dt.strftime("%Y-%m-%d").tolist(), ["2024-01-01", "2024-01-03"])
        self.assertEqual(series["hit"].tolist(), [True, True])

    def test_soccer_certain_probabilities(self):
        frame = soccer_frame(
            [
                ("2024-01-01", "a", "b", "H", (1.0, 0.0, 0.0)),
                ("2024-01-02", "a", "b", "H", (0.0, 0.0, 1.0)),
            ]
        )
        series = hit_series(frame, "soccer", "m")
        self.assertEqual(series["confidence"].tolist(), [1.0, 1.0])
        self.assertEqual(series["hit"].tolist(), [True, False])

    def test_nba_exactly_half_picks_home(self):
        frame = nba_frame([("2024-01-01", 1, 2, 1, 0.5), ("2024-01-02", 1, 2, 0, 0.5)])
        series = hit_series(frame, "nba", "p_m")
        self.assertEqual(series["hit"].tolist(), [True, False])
        self.assertEqual(series["confidence"].tolist(), [0.5, 0.5])

    def test_nba_confidence_is_the_larger_side_and_extremes_work(self):
        frame = nba_frame(
            [
                ("2024-01-01", 1, 2, 0, 0.2),
                ("2024-01-02", 1, 2, 1, 1.0),
                ("2024-01-03", 1, 2, 1, 0.0),
                ("2024-01-04", 1, 2, 1, 0.7),
            ]
        )
        series = hit_series(frame, "nba", "p_m")
        np.testing.assert_allclose(series["confidence"], [0.8, 1.0, 1.0, 0.7])
        self.assertEqual(series["hit"].tolist(), [True, True, False, True])

    def test_nba_drops_games_without_a_probability(self):
        frame = nba_frame([("2024-01-01", 1, 2, 1, None), ("2024-01-02", 1, 2, 1, 0.9)])
        self.assertEqual(len(hit_series(frame, "nba", "p_m")), 1)

    def test_empty_when_nothing_is_priced(self):
        series = hit_series(nba_frame([("2024-01-01", 1, 2, 1, None)]), "nba", "p_m")
        self.assertEqual(len(series), 0)
        self.assertEqual(list(series.columns), ["date", "confidence", "hit"])

    def test_unknown_model_and_dataset_name_the_bad_value_and_the_valid_ones(self):
        soccer = soccer_frame([("2024-01-01", "a", "b", "H", (0.5, 0.3, 0.2))])
        with self.assertRaisesRegex(ValueError, r"'nope'.*\bm\b"):
            hit_series(soccer, "soccer", "nope")
        nba = nba_frame([("2024-01-01", 1, 2, 1, 0.6)])
        with self.assertRaisesRegex(ValueError, r"'p_x'.*\bp_m\b"):
            hit_series(nba, "nba", "p_x")
        with self.assertRaisesRegex(ValueError, r"'tennis'.*soccer.*nba"):
            hit_series(nba, "tennis", "p_m")


class RunTests(unittest.TestCase):
    def test_longest_run_edge_cases(self):
        self.assertEqual(longest_run([], True), 0)
        self.assertEqual(longest_run([], False), 0)
        self.assertEqual(longest_run([True], True), 1)
        self.assertEqual(longest_run([True], False), 0)
        series = [True, True, False, True, True, True, False, False, True]
        self.assertEqual(longest_run(series, True), 3)
        self.assertEqual(longest_run(series, False), 2)
        self.assertEqual(longest_run(pd.Series(series), True), 3)

    def test_longest_run_matches_a_plain_loop_on_random_series(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            hits = rng.random(rng.integers(1, 60)) < rng.random()
            for value in (True, False):
                best = run = 0
                for h in hits:
                    run = run + 1 if h == value else 0
                    best = max(best, run)
                self.assertEqual(longest_run(hits, value), best)

    def test_current_run(self):
        self.assertEqual(current_run([]), (True, 0))
        self.assertEqual(current_run([False]), (False, 1))
        self.assertEqual(current_run([True, False, False, False]), (False, 3))
        self.assertEqual(current_run([False, True, True]), (True, 2))
        self.assertEqual(current_run([True, True, True]), (True, 3))
        self.assertEqual(current_run(pd.Series([True, False])), (False, 1))

    def test_run_functions_reject_two_dimensional_input(self):
        with self.assertRaises(ValueError):
            longest_run([[True, False]], True)
        with self.assertRaises(ValueError):
            current_run([[True, False]])


class ChanceBandTests(unittest.TestCase):
    def test_certain_model_always_hits_the_whole_series(self):
        band = chance_band(np.ones(40), observed_hit=40, observed_miss=0, n_sim=50)
        self.assertEqual((band.hit_low, band.hit_high), (40, 40))
        self.assertEqual((band.miss_low, band.miss_high), (0, 0))
        self.assertEqual(band.p_hit, 1.0)
        self.assertEqual(band.p_miss, 1.0)
        self.assertEqual((band.n_sim, band.seed), (50, 0))

    def test_hopeless_model_never_hits(self):
        band = chance_band(np.zeros(25), observed_hit=1, observed_miss=25, n_sim=50)
        self.assertEqual((band.hit_low, band.hit_high), (0, 0))
        self.assertEqual((band.miss_low, band.miss_high), (25, 25))
        self.assertEqual(band.p_hit, 0.0)
        self.assertEqual(band.p_miss, 1.0)

    def test_one_fair_game_hits_half_the_time(self):
        band = chance_band([0.5], observed_hit=1, observed_miss=1, n_sim=4000, seed=1)
        self.assertAlmostEqual(band.p_hit, 0.5, delta=0.05)
        self.assertAlmostEqual(band.p_miss, 0.5, delta=0.05)

    def test_empty_series(self):
        band = chance_band([], observed_hit=0, observed_miss=0, n_sim=10)
        self.assertEqual((band.hit_low, band.hit_high, band.miss_low, band.miss_high), (0, 0, 0, 0))
        self.assertEqual((band.p_hit, band.p_miss), (1.0, 1.0))

    def test_band_is_ordered_and_covers_the_typical_run_of_fair_coins(self):
        band = chance_band(np.full(500, 0.5), observed_hit=5, observed_miss=5, seed=2)
        self.assertLessEqual(band.hit_low, band.hit_high)
        self.assertLessEqual(band.miss_low, band.miss_high)
        self.assertTrue(6 <= band.hit_low <= band.hit_high <= 14)
        self.assertGreater(band.p_hit, 0.99)

    def test_same_seed_is_identical_and_another_seed_differs(self):
        conf = np.full(300, 0.55)
        one = chance_band(conf, 9, 9, n_sim=300, seed=4)
        self.assertEqual(one, chance_band(conf, 9, 9, n_sim=300, seed=4))
        other = chance_band(conf, 9, 9, n_sim=300, seed=5)
        self.assertNotEqual(one.p_hit, other.p_hit)

    def test_result_does_not_depend_on_how_rows_are_chunked(self):
        conf = np.full(250, 0.6)
        whole = chance_band(conf, 12, 8, n_sim=40, seed=9)
        with mock.patch.object(streaks, "_CHUNK_CELLS", 1000):
            self.assertEqual(whole, chance_band(conf, 12, 8, n_sim=40, seed=9))

    def test_invalid_arguments_are_rejected(self):
        for bad in ([1.2], [-0.1], [NAN], [[0.5, 0.5]]):
            with self.assertRaises(ValueError):
                chance_band(bad, 1, 1)
        with self.assertRaises(ValueError):
            chance_band([0.5], 1, 1, n_sim=0)
        with self.assertRaises(ValueError):
            chance_band([0.5], 1, 1, alpha=1.0)


class TeamRunsTests(unittest.TestCase):
    def test_draw_ends_a_win_run_but_extends_an_unbeaten_run(self):
        # Team a: W D W W L L, then nothing; team b is the opponent every time.
        results = ["H", "D", "H", "H", "A", "A"]
        frame = soccer_frame([(f"2024-01-0{i + 1}", "a", "b", o, None) for i, o in enumerate(results)])
        table = team_runs(frame, "soccer").set_index("team")
        a, b = table.loc["a"], table.loc["b"]
        self.assertEqual(a["games"], 6)
        self.assertEqual((a["longest_win"], a["longest_unbeaten"], a["longest_losing"]), (2, 4, 2))
        self.assertEqual((a["current_kind"], a["current_length"]), ("loss", 2))
        self.assertEqual((b["longest_win"], b["longest_unbeaten"], b["longest_losing"]), (2, 2, 2))
        self.assertEqual((b["current_kind"], b["current_length"]), ("win", 2))

    def test_draw_ends_a_losing_run(self):
        frame = soccer_frame(
            [
                ("2024-01-01", "a", "b", "A", None),
                ("2024-01-02", "a", "b", "D", None),
                ("2024-01-03", "a", "b", "A", None),
            ]
        )
        a = team_runs(frame, "soccer").set_index("team").loc["a"]
        self.assertEqual(a["longest_losing"], 1)
        self.assertEqual((a["current_kind"], a["current_length"]), ("loss", 1))
        b = team_runs(frame, "soccer").set_index("team").loc["b"]
        self.assertEqual((b["longest_win"], b["longest_unbeaten"]), (1, 3))

    def test_team_with_one_match_and_current_draw(self):
        frame = soccer_frame([("2024-01-01", "a", "b", "D", None), ("2024-01-02", "c", "d", "H", None)])
        table = team_runs(frame, "soccer").set_index("team")
        self.assertEqual(table.loc["a", "games"], 1)
        self.assertEqual(
            table.loc["a", ["longest_win", "longest_unbeaten", "longest_losing", "current_kind", "current_length"]].tolist(),
            [0, 1, 0, "draw", 1],
        )
        self.assertEqual(table.loc["d", ["longest_win", "longest_losing", "current_kind"]].tolist(), [0, 1, "loss"])

    def test_games_are_ordered_by_date_then_id_not_by_row_order(self):
        frame = soccer_frame(
            [
                ("2024-01-03", "a", "b", "A", None),
                ("2024-01-01", "a", "b", "H", None),
                ("2024-01-02", "a", "b", "H", None),
            ]
        )
        frame["match_id"] = [2, 0, 1]
        a = team_runs(frame, "soccer").set_index("team").loc["a"]
        self.assertEqual(a["longest_win"], 2)
        self.assertEqual((a["current_kind"], a["current_length"]), ("loss", 1))

    def test_same_day_games_follow_match_id(self):
        frame = soccer_frame(
            [("2024-01-01", "a", "b", "A", None), ("2024-01-01", "a", "c", "H", None)]
        )
        frame["match_id"] = [5, 4]
        a = team_runs(frame, "soccer").set_index("team").loc["a"]
        self.assertEqual((a["current_kind"], a["current_length"]), ("loss", 1))

    def test_nba_has_no_draws_so_unbeaten_equals_win(self):
        frame = nba_frame(
            [
                ("2024-01-01", 1, 2, 1, None),
                ("2024-01-02", 2, 1, 0, None),
                ("2024-01-03", 1, 3, 0, None),
                ("2024-01-04", 3, 1, 1, None),
            ]
        )
        table = team_runs(frame, "nba").set_index("team")
        self.assertTrue((table["longest_unbeaten"] == table["longest_win"]).all())
        self.assertEqual(table.loc[1, ["games", "longest_win", "longest_losing", "current_kind", "current_length"]].tolist(), [4, 2, 2, "loss", 2])
        self.assertEqual(table.loc[3, ["longest_win", "current_kind"]].tolist(), [2, "win"])

    def test_empty_frame_gives_an_empty_table_with_the_columns(self):
        table = team_runs(soccer_frame([]), "soccer")
        self.assertEqual(len(table), 0)
        self.assertEqual(
            list(table.columns),
            ["team", "games", "longest_win", "longest_unbeaten", "longest_losing", "current_kind", "current_length"],
        )

    def test_unknown_dataset(self):
        with self.assertRaisesRegex(ValueError, "'rugby'"):
            team_runs(soccer_frame([]), "rugby")


class RollingBrierTests(unittest.TestCase):
    def test_nba_window_drops_the_first_values(self):
        frame = nba_frame(
            [
                ("2024-01-01", 1, 2, 1, 1.0),
                ("2024-01-02", 1, 2, 1, 0.5),
                ("2024-01-03", 1, 2, 0, 0.0),
                ("2024-01-04", 1, 2, 1, 0.0),
            ]
        )
        series = rolling_brier(frame, "nba", "p_m", 2)
        self.assertEqual(series.index.name, "date")
        self.assertEqual(series.index.strftime("%Y-%m-%d").tolist(), ["2024-01-02", "2024-01-03", "2024-01-04"])
        np.testing.assert_allclose(series.to_numpy(), [0.125, 0.125, 0.5])

    def test_soccer_skips_unpriced_rows_and_window_one_keeps_all(self):
        frame = soccer_frame(
            [
                ("2024-01-01", "a", "b", "H", (1.0, 0.0, 0.0)),
                ("2024-01-02", "a", "b", "H", None),
                ("2024-01-03", "a", "b", "D", (0.5, 0.25, 0.25)),
            ]
        )
        series = rolling_brier(frame, "soccer", "m", 1)
        np.testing.assert_allclose(series.to_numpy(), [0.0, 0.25 + 0.5625 + 0.0625])
        self.assertEqual(series.index.strftime("%Y-%m-%d").tolist(), ["2024-01-01", "2024-01-03"])

    def test_window_longer_than_the_series_and_empty_series(self):
        frame = nba_frame([("2024-01-01", 1, 2, 1, 0.9)])
        self.assertEqual(len(rolling_brier(frame, "nba", "p_m", 2)), 0)
        self.assertEqual(len(rolling_brier(nba_frame([("2024-01-01", 1, 2, 1, None)]), "nba", "p_m", 1)), 0)

    def test_window_must_be_positive(self):
        with self.assertRaises(ValueError):
            rolling_brier(nba_frame([("2024-01-01", 1, 2, 1, 0.9)]), "nba", "p_m", 0)

    def test_unknown_model(self):
        with self.assertRaisesRegex(ValueError, "'zzz'"):
            rolling_brier(nba_frame([("2024-01-01", 1, 2, 1, 0.9)]), "nba", "zzz", 1)


if __name__ == "__main__":
    unittest.main()
