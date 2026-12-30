from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from alttez.explorer.tables import brier_by_period, calibration_table, draw_rate_table, elo_timeline

NAN = float("nan")
UNIFORM = (1 / 3, 1 / 3, 1 / 3)


def soccer_frame(rows):
    """Rows of (date, home, away, outcome, model (H, D, A) or None, baseline (H, D, A))."""
    model = np.array([r[4] if r[4] is not None else (NAN,) * 3 for r in rows], dtype=float).reshape(-1, 3)
    base = np.array([r[5] for r in rows], dtype=float).reshape(-1, 3)
    return pd.DataFrame(
        {
            "match_id": np.arange(len(rows)),
            "date": pd.to_datetime([r[0] for r in rows]),
            "year": [int(r[0][:4]) for r in rows],
            "home_team": [r[1] for r in rows],
            "away_team": [r[2] for r in rows],
            "outcome": [r[3] for r in rows],
            "elo_home_before": 1500.0 + np.arange(len(rows)),
            "elo_away_before": 1400.0 + np.arange(len(rows)),
            "m_H": model[:, 0],
            "m_D": model[:, 1],
            "m_A": model[:, 2],
            "b_H": base[:, 0],
            "b_D": base[:, 1],
            "b_A": base[:, 2],
        }
    )


def nba_frame(rows):
    """Rows of (date, season, home_win, model p or None, baseline p)."""
    return pd.DataFrame(
        {
            "game_id": np.arange(len(rows)),
            "game_date": pd.to_datetime([r[0] for r in rows]),
            "season": [r[1] for r in rows],
            "home_team": 1,
            "away_team": 2,
            "home_win": [r[2] for r in rows],
            "p_m": [NAN if r[3] is None else r[3] for r in rows],
            "p_b": [r[4] for r in rows],
        }
    )


class CalibrationTableTests(unittest.TestCase):
    def test_soccer_bins_frequencies_and_wilson_interval(self):
        # Five matches with p(H) = 1.0 that all end H, one with p(H) = 0.0 that ends A, one in the middle.
        rows = [("2024-01-01", "a", "b", "H", (1.0, 0.0, 0.0), UNIFORM)] * 5
        rows += [("2024-01-02", "a", "b", "A", (0.0, 0.5, 0.5), UNIFORM), ("2024-01-03", "a", "b", "D", (0.55, 0.3, 0.15), UNIFORM)]
        table = calibration_table(soccer_frame(rows), "soccer", "m", n_bins=10)
        self.assertEqual(table["n"].tolist(), [1, 0, 0, 0, 0, 1, 0, 0, 0, 5])
        self.assertEqual(list(table.columns), ["bin", "n", "mean_p", "freq", "freq_low", "freq_high"])
        top = table.iloc[9]
        self.assertEqual((top["mean_p"], top["freq"], top["freq_high"]), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(top["freq_low"], 0.5655, places=3)
        self.assertEqual(table.iloc[0]["freq"], 0.0)
        self.assertEqual(table.iloc[0]["freq_low"], 0.0)
        self.assertAlmostEqual(table.iloc[0]["freq_high"], 0.7935, places=3)

    def test_empty_bins_are_nan(self):
        rows = [("2024-01-01", "a", "b", "H", (0.95, 0.03, 0.02), UNIFORM)]
        table = calibration_table(soccer_frame(rows), "soccer", "m")
        empty = table[table["n"] == 0]
        self.assertEqual(len(empty), 9)
        for column in ("mean_p", "freq", "freq_low", "freq_high"):
            self.assertTrue(empty[column].isna().all(), column)

    def test_wilson_interval_of_five_in_ten(self):
        frame = nba_frame([("2024-01-01", 2024, i % 2, 0.55, 0.5) for i in range(10)])
        table = calibration_table(frame, "nba", "p_m")
        bin5 = table.iloc[5]
        self.assertEqual((bin5["n"], bin5["freq"]), (10, 0.5))
        self.assertAlmostEqual(bin5["freq_low"], 0.2366, places=3)
        self.assertAlmostEqual(bin5["freq_high"], 0.7634, places=3)

    def test_outcome_selects_the_class_and_is_validated(self):
        rows = [("2024-01-01", "a", "b", "D", (0.2, 0.7, 0.1), UNIFORM)]
        draw = calibration_table(soccer_frame(rows), "soccer", "m", outcome="D")
        self.assertEqual((draw.iloc[7]["mean_p"], draw.iloc[7]["freq"]), (0.7, 1.0))
        home = calibration_table(soccer_frame(rows), "soccer", "m", outcome="H")
        self.assertEqual(home.iloc[2]["freq"], 0.0)
        with self.assertRaisesRegex(ValueError, "'X'.*H, D, A"):
            calibration_table(soccer_frame(rows), "soccer", "m", outcome="X")

    def test_nba_ignores_outcome_and_drops_nan_rows(self):
        frame = nba_frame([("2024-01-01", 2024, 1, 0.9, 0.5), ("2024-01-02", 2024, 0, None, 0.5)])
        table = calibration_table(frame, "nba", "p_m", outcome="whatever", n_bins=5)
        self.assertEqual(table["n"].sum(), 1)
        self.assertEqual(table.iloc[4]["freq"], 1.0)

    def test_unknown_model(self):
        with self.assertRaisesRegex(ValueError, "'zzz'"):
            calibration_table(nba_frame([("2024-01-01", 2024, 1, 0.6, 0.5)]), "nba", "zzz")


class BrierByPeriodTests(unittest.TestCase):
    def test_per_year_means_and_difference(self):
        rows = [
            ("2023-01-01", "a", "b", "H", (1.0, 0.0, 0.0), UNIFORM),
            ("2023-01-02", "a", "b", "A", (0.0, 0.0, 1.0), UNIFORM),
            ("2024-01-01", "a", "b", "H", (0.0, 0.0, 1.0), UNIFORM),
        ]
        table = brier_by_period(soccer_frame(rows), "soccer", "m", "b", n_boot=200)
        self.assertEqual(list(table.columns), ["period", "n", "brier_model", "brier_baseline", "diff", "ci_low", "ci_high"])
        self.assertEqual(table["period"].tolist(), [2023, 2024])
        self.assertEqual(table["n"].tolist(), [2, 1])
        uniform_loss = (1 - 1 / 3) ** 2 + 2 * (1 / 3) ** 2
        np.testing.assert_allclose(table["brier_model"], [0.0, 2.0])
        np.testing.assert_allclose(table["brier_baseline"], [uniform_loss, uniform_loss])
        np.testing.assert_allclose(table["diff"], table["brier_model"] - table["brier_baseline"])
        self.assertTrue(((table["ci_low"] <= table["diff"]) & (table["diff"] <= table["ci_high"])).all())

    def test_only_games_both_models_priced_count(self):
        rows = [
            ("2024-01-01", "a", "b", "H", (1.0, 0.0, 0.0), UNIFORM),
            ("2024-01-02", "a", "b", "H", None, (1.0, 0.0, 0.0)),
        ]
        table = brier_by_period(soccer_frame(rows), "soccer", "m", "b", n_boot=50)
        self.assertEqual(table["n"].tolist(), [1])
        self.assertAlmostEqual(table.loc[0, "brier_baseline"], (1 - 1 / 3) ** 2 + 2 / 9)

    def test_games_on_one_date_resample_as_one_block(self):
        same_day = [("2024-03-01", "a", "b", "H", (0.9, 0.05, 0.05), UNIFORM)] * 6
        one_block = brier_by_period(soccer_frame(same_day), "soccer", "m", "b", n_boot=300)
        self.assertEqual(one_block.loc[0, "ci_low"], one_block.loc[0, "ci_high"])
        spread = [(f"2024-03-0{i + 1}", "a", "b", "H" if i % 2 else "A", (0.9, 0.05, 0.05), UNIFORM) for i in range(6)]
        many_blocks = brier_by_period(soccer_frame(spread), "soccer", "m", "b", n_boot=300)
        self.assertLess(many_blocks.loc[0, "ci_low"], many_blocks.loc[0, "ci_high"])

    def test_seed_reproducible_and_nba_uses_season(self):
        rows = [(f"2022-0{1 + i % 9}-{1 + i // 9:02d}", 2022 + i % 2, i % 2, 0.6, 0.5) for i in range(18)]
        frame = nba_frame(rows)
        one = brier_by_period(frame, "nba", "p_m", "p_b", n_boot=100, seed=3)
        pd.testing.assert_frame_equal(one, brier_by_period(frame, "nba", "p_m", "p_b", n_boot=100, seed=3))
        self.assertEqual(one["period"].tolist(), [2022, 2023])
        self.assertEqual(one["n"].tolist(), [9, 9])

    def test_nothing_priced_gives_an_empty_table(self):
        frame = nba_frame([("2024-01-01", 2024, 1, None, 0.5)])
        table = brier_by_period(frame, "nba", "p_m", "p_b")
        self.assertEqual(len(table), 0)
        self.assertEqual(list(table.columns), ["period", "n", "brier_model", "brier_baseline", "diff", "ci_low", "ci_high"])

    def test_unknown_baseline(self):
        with self.assertRaisesRegex(ValueError, "'ghost'"):
            brier_by_period(nba_frame([("2024-01-01", 2024, 1, 0.6, 0.5)]), "nba", "p_m", "ghost")


class DrawRateTableTests(unittest.TestCase):
    def test_per_year_predicted_and_observed_draw_rate(self):
        rows = [
            ("2023-01-01", "a", "b", "D", (0.4, 0.3, 0.3), UNIFORM),
            ("2023-01-02", "a", "b", "H", (0.4, 0.1, 0.5), UNIFORM),
            ("2023-01-03", "a", "b", "H", None, UNIFORM),
            ("2024-01-01", "a", "b", "D", (0.3, 0.4, 0.3), UNIFORM),
        ]
        table = draw_rate_table(soccer_frame(rows), "m")
        self.assertEqual(list(table.columns), ["period", "n", "predicted_draw", "observed_draw"])
        self.assertEqual(table["period"].tolist(), [2023, 2024])
        self.assertEqual(table["n"].tolist(), [2, 1])
        np.testing.assert_allclose(table["predicted_draw"], [0.2, 0.4])
        np.testing.assert_allclose(table["observed_draw"], [0.5, 1.0])

    def test_nba_frame_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "soccer"):
            draw_rate_table(nba_frame([("2024-01-01", 2024, 1, 0.6, 0.5)]), "p_m")

    def test_unknown_model(self):
        rows = [("2024-01-01", "a", "b", "D", (0.3, 0.4, 0.3), UNIFORM)]
        with self.assertRaisesRegex(ValueError, "'ghost'"):
            draw_rate_table(soccer_frame(rows), "ghost")


class EloTimelineTests(unittest.TestCase):
    def test_matches_from_either_side_in_date_order_with_team_result(self):
        rows = [
            ("2024-01-01", "a", "b", "H", None, UNIFORM),
            ("2024-01-02", "c", "a", "H", None, UNIFORM),
            ("2024-01-03", "a", "d", "D", None, UNIFORM),
            ("2024-01-04", "e", "a", "A", None, UNIFORM),
        ]
        timeline = elo_timeline(soccer_frame(rows), "a")
        self.assertEqual(list(timeline.columns), ["date", "elo_before", "opponent", "result"])
        self.assertEqual(timeline["opponent"].tolist(), ["b", "c", "d", "e"])
        self.assertEqual(timeline["result"].tolist(), ["W", "L", "D", "W"])
        self.assertEqual(timeline["elo_before"].tolist(), [1500.0, 1401.0, 1502.0, 1403.0])
        self.assertEqual(timeline["date"].dt.strftime("%Y-%m-%d").tolist(), ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])

    def test_team_with_one_match(self):
        timeline = elo_timeline(soccer_frame([("2024-01-01", "a", "b", "A", None, UNIFORM)]), "b")
        self.assertEqual(timeline["result"].tolist(), ["W"])
        self.assertEqual(timeline["elo_before"].tolist(), [1400.0])

    def test_same_day_matches_follow_match_id(self):
        frame = soccer_frame([("2024-01-01", "a", "b", "H", None, UNIFORM), ("2024-01-01", "c", "a", "A", None, UNIFORM)])
        frame["match_id"] = [9, 3]
        self.assertEqual(elo_timeline(frame, "a")["opponent"].tolist(), ["c", "b"])

    def test_unknown_team_and_nba_frame_raise(self):
        with self.assertRaisesRegex(ValueError, "'zz'"):
            elo_timeline(soccer_frame([("2024-01-01", "a", "b", "H", None, UNIFORM)]), "zz")
        with self.assertRaisesRegex(ValueError, "soccer"):
            elo_timeline(nba_frame([("2024-01-01", 2024, 1, 0.6, 0.5)]), 1)


if __name__ == "__main__":
    unittest.main()
