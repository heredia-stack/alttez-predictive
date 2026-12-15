from __future__ import annotations

import math
import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alttez.nba import predict
from alttez.nba.store import ServedModel
from alttez.reports import nba_decision_context as ctx
from alttez.reports.nba_digest import DigestInput
from alttez.snapshot import NBA, Snapshot, parse_manifest, read_snapshot
from tests.test_nba_store import make_row

NAN = float("nan")
SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "data" / "snapshot"
MANIFEST = parse_manifest((SNAPSHOT_DIR / "manifest.json").read_text(encoding="utf-8"))
TIPOFF = datetime(2026, 12, 15, 2, 0, tzinfo=UTC)


def nan(value):
    return NAN if value is None else value


def frame(rows):
    """Rows of (home_win, p_blend, p_elo_platt, p_market); None means the model did not price the game."""
    return pd.DataFrame(
        {
            "game_id": np.arange(len(rows)),
            "game_date": pd.to_datetime(["2024-01-01"] * len(rows)),
            "season": 2024,
            "season_type": "regular",
            "home_team": 1,
            "away_team": 2,
            "home_margin": 0,
            "home_win": [r[0] for r in rows],
            "elo_margin": 0.0,
            "market_margin": 0.0,
            "has_line": [r[3] is not None for r in rows],
            "p_blend": [nan(r[1]) for r in rows],
            "p_elo_platt": [nan(r[2]) for r in rows],
            "p_market": [nan(r[3]) for r in rows],
        }
    )


def snapshot(rows) -> Snapshot:
    return Snapshot(MANIFEST, {NBA: frame(rows)})


def planned(game_id, *, p_served, p_elo=None, market=None, home="BOS", away="NY"):
    row = make_row(
        game_id,
        p_served=p_served,
        market=market,
        p_home_elo=p_served if p_elo is None else p_elo,
        tipoff_utc=TIPOFF.replace(hour=game_id % 20),
        served_model=ServedModel.BLEND if market is not None else ServedModel.ELO_PLATT,
    )
    return predict.PlannedPrediction(row, home, away)


def digest(*games) -> DigestInput:
    run = predict.PredictionRun(tuple(games), (), TIPOFF.date(), (1994, 2026), 7000)
    return DigestInput(today=TIPOFF.date(), run=run, graded_this_run=0, unresolved=0, summary=None)


def filler(n, *, p=0.65, wins=None):
    """``n`` games the blend and Elo both price at ``p`` for the home side, ``wins`` of them won by home."""
    wins = round(n * p) if wins is None else wins
    return [(1 if i < wins else 0, p, p, p) for i in range(n)]


class BandTests(unittest.TestCase):
    def test_a_game_lands_in_the_band_of_its_favored_side_with_lower_edge_included(self):
        rows = [
            (1, None, 0.5, None),  # exactly a coin flip: favored side is home
            (0, None, 0.35, None),  # away favored at 65%, away won
            (1, None, 0.7, None),  # exactly 70% is the 70 to 80 band
            (1, None, 0.2, None),  # away favored at 80%, home won: a miss
            (1, None, 1.0, None),  # certainty belongs to the last band
            (1, None, 0.9, None),
        ]
        bands = ctx.confidence_bands(frame(rows), "p_elo_platt")
        by_low = {round(b.low, 1): b for b in bands}
        self.assertEqual((by_low[0.5].n, by_low[0.5].hit_rate), (1, 1.0))
        self.assertEqual((by_low[0.6].n, by_low[0.6].hit_rate), (1, 1.0))
        self.assertEqual((by_low[0.7].n, by_low[0.7].hit_rate), (1, 1.0))
        self.assertEqual((by_low[0.8].n, by_low[0.8].hit_rate), (1, 0.0))
        self.assertEqual((by_low[0.9].n, by_low[0.9].hit_rate), (2, 1.0))
        self.assertEqual(sum(b.n for b in bands), len(rows))

    def test_games_the_model_did_not_price_are_left_out(self):
        bands = ctx.confidence_bands(frame([(1, 0.7, 0.7, 0.7), (1, None, 0.7, None)]), "p_blend")
        self.assertEqual(sum(b.n for b in bands), 1)

    def test_interval_is_the_wilson_interval_of_the_hit_rate(self):
        band = ctx.confidence_bands(frame(filler(100, p=0.65, wins=65)), "p_elo_platt")[1]
        self.assertEqual((band.n, band.hit_rate), (100, 0.65))
        self.assertAlmostEqual(band.ci_low, 0.5525, places=3)
        self.assertAlmostEqual(band.ci_high, 0.7366, places=3)

    def test_an_empty_band_has_no_rate(self):
        band = ctx.confidence_bands(frame(filler(60, p=0.65)), "p_elo_platt")[4]
        self.assertEqual(band.n, 0)
        self.assertTrue(math.isnan(band.hit_rate))
        self.assertFalse(band.enough)

    def test_fifty_games_are_enough_and_forty_nine_are_not(self):
        for n, expected in ((49, False), (50, True)):
            context = ctx.build_decision_context(snapshot(filler(n)), digest(planned(1, p_served=0.65)))
            reading = context.per_game[0]
            self.assertEqual(reading.band.n, n)
            self.assertEqual(reading.band.enough, expected)
            self.assertEqual("too few games to say" in reading.trust_sentence, not expected, n)

    def test_the_real_snapshot_prices_every_game_once_per_model(self):
        loaded = read_snapshot(SNAPSHOT_DIR)
        info = loaded.frames[NBA]
        context = ctx.build_decision_context(loaded, digest())
        self.assertEqual(sum(b.n for b in context.bands_for("p_blend")), int(info["has_line"].sum()))
        self.assertEqual(sum(b.n for b in context.bands_for("p_elo_platt")), len(info))
        self.assertEqual(len(context.bands), 10)


class DisagreementTests(unittest.TestCase):
    def test_record_counts_only_gaps_of_three_points_or_more_and_scores_both_sides(self):
        rows = [
            (1, None, 0.60, 0.50),  # gap 10, model closer to a home win
            (1, None, 0.30, 0.45),  # gap 15, market closer
            (0, None, 0.47, 0.44),  # gap of exactly 3 points, market closer to a home loss
            (1, None, 0.52, 0.50),  # gap 2, left out
            (1, None, 0.50, 0.50),  # identical, left out
            (1, None, 0.90, None),  # no line, left out
        ]
        record = ctx.disagreement_record(frame(rows))
        self.assertEqual(record.n, 3)
        self.assertAlmostEqual(record.market_closer_share, 2 / 3)
        self.assertAlmostEqual(record.brier_model, (0.4**2 + 0.7**2 + 0.47**2) / 3)
        self.assertAlmostEqual(record.brier_market, (0.5**2 + 0.55**2 + 0.44**2) / 3)
        self.assertAlmostEqual(record.model_closer_share, 1 / 3)

    def test_no_gap_that_large_gives_an_empty_record_that_says_it_cannot_say(self):
        record = ctx.disagreement_record(frame([(1, None, 0.55, 0.55)] * 80))
        self.assertEqual(record.n, 0)
        self.assertTrue(math.isnan(record.market_closer_share))
        self.assertIn("too few", record.sentence)

    def test_fewer_than_fifty_disagreements_are_too_few_to_say(self):
        record = ctx.disagreement_record(frame([(1, None, 0.60, 0.50)] * 49))
        self.assertFalse(record.enough)
        self.assertIn("too few", record.sentence)
        self.assertTrue(ctx.disagreement_record(frame([(1, None, 0.60, 0.50)] * 50)).enough)

    def test_cost_of_no_line_scores_both_on_the_lined_games_only(self):
        cost = ctx.no_line_cost(frame([(1, None, 0.8, 0.9), (0, None, 0.6, 0.5), (1, None, 0.7, None)]))
        self.assertEqual(cost.n, 2)
        self.assertAlmostEqual(cost.brier_elo_platt, (0.2**2 + 0.6**2) / 2)
        self.assertAlmostEqual(cost.brier_market, (0.1**2 + 0.5**2) / 2)

    def test_the_real_snapshot_has_a_large_record_whose_two_shares_add_to_one(self):
        loaded = read_snapshot(SNAPSHOT_DIR)
        record = ctx.disagreement_record(loaded.frames[NBA])
        self.assertGreater(record.n, 1000)
        self.assertTrue(0 < record.market_closer_share < 1)
        self.assertAlmostEqual(record.market_closer_share + record.model_closer_share, 1.0)


class ReadingTests(unittest.TestCase):
    def setUp(self):
        self.base = snapshot(filler(120, p=0.65) + [(1, None, 0.55, 0.55)] * 5)

    def build(self, *games):
        return ctx.build_decision_context(self.base, digest(*games))

    def test_a_probability_of_exactly_one_half_favors_home_and_is_a_coin_flip(self):
        (reading,) = self.build(planned(1, p_served=0.5)).per_game
        self.assertEqual(reading.favorite_abbreviation, "BOS")
        self.assertEqual(reading.confidence, 0.5)
        self.assertTrue(reading.coin_flip)
        self.assertEqual(reading.band.low, 0.5)

    def test_fifty_five_percent_is_not_a_coin_flip_and_fifty_four_is(self):
        flags = [r.coin_flip for r in self.build(planned(1, p_served=0.55), planned(2, p_served=0.45), planned(3, p_served=0.54)).per_game]
        self.assertEqual(sorted(flags), [False, False, True])

    def test_a_game_without_a_line_is_flagged_and_judged_by_the_elo_model(self):
        (reading,) = self.build(planned(1, p_served=0.72)).per_game
        self.assertTrue(reading.no_line)
        self.assertIsNone(reading.market_gap)
        self.assertFalse(reading.disagrees)
        self.assertEqual(reading.band.model_id, "p_elo_platt")
        self.assertIn("no betting line", reading.gap_sentence)

    def test_a_lined_game_is_judged_by_the_blend_and_gapped_with_elo(self):
        (reading,) = self.build(planned(1, p_served=0.62, p_elo=0.55, market=0.60)).per_game
        self.assertFalse(reading.no_line)
        self.assertEqual(reading.band.model_id, "p_blend")
        self.assertAlmostEqual(reading.market_gap, -5.0)
        self.assertTrue(reading.disagrees)

    def test_a_gap_of_exactly_three_points_disagrees_and_two_point_nine_does_not(self):
        three = self.build(planned(1, p_served=0.47, p_elo=0.47, market=0.44)).per_game[0]
        under = self.build(planned(2, p_served=0.47, p_elo=0.47, market=0.441)).per_game[0]
        self.assertTrue(three.disagrees)
        self.assertFalse(under.disagrees)

    def test_identical_model_and_market_do_not_disagree(self):
        (reading,) = self.build(planned(1, p_served=0.6, p_elo=0.6, market=0.6)).per_game
        self.assertEqual(reading.market_gap, 0.0)
        self.assertFalse(reading.disagrees)
        self.assertIn("the market 60%", reading.gap_sentence)

    def test_a_day_with_no_lined_game_has_nothing_to_compare(self):
        context = self.build(planned(1, p_served=0.6), planned(2, p_served=0.7))
        self.assertEqual(context.disagreements, ())
        self.assertIn("nothing to compare", context.agreement_sentence)
        self.assertEqual(len(context.no_line), 2)
        self.assertIn("2 of 2 games have no betting line", context.no_line_sentence)

    def test_a_day_with_games_but_no_gap_says_what_that_means(self):
        context = self.build(planned(1, p_served=0.6, p_elo=0.6, market=0.61), planned(2, p_served=0.6))
        self.assertIn("no second opinion", context.agreement_sentence)

    def test_a_day_with_no_games_has_no_game_sentences_but_keeps_the_evidence(self):
        context = ctx.build_decision_context(self.base, digest())
        self.assertEqual(context.per_game, ())
        self.assertIsNone(context.agreement_sentence)
        self.assertIsNone(context.coin_flip_sentence)
        self.assertIsNone(context.no_line_sentence)
        self.assertEqual(context.headline, ctx.NO_STRONG_CALLS)
        self.assertEqual(len(context.bands), 10)

    def test_games_are_read_in_tipoff_order_and_found_by_id(self):
        context = self.build(planned(7, p_served=0.6), planned(3, p_served=0.7))
        self.assertEqual([r.game_id for r in context.per_game], [3, 7])
        self.assertEqual(context.reading(7).p_home, 0.6)
        self.assertIsNone(context.reading(99))

    def test_strongest_calls_share_a_group_only_when_they_share_a_band_and_model(self):
        context = self.build(
            planned(1, p_served=0.82), planned(2, p_served=0.85), planned(3, p_served=0.72), planned(4, p_served=0.6)
        )
        self.assertEqual([len(g) for g in context.strongest_groups], [2, 1])


class HeadlineTests(unittest.TestCase):
    def setUp(self):
        self.base = snapshot(filler(120, p=0.65) + [(1, None, 0.60, 0.50)] * 60)

    def headline(self, *games):
        return ctx.build_decision_context(self.base, digest(*games)).headline

    def test_a_disagreement_comes_first_and_carries_its_record(self):
        text = self.headline(planned(1, p_served=0.9, p_elo=0.9), planned(2, p_served=0.6, p_elo=0.55, market=0.62))
        self.assertIn("differ on New York Knicks at Boston Celtics", text)
        self.assertIn("in 60 earlier games with a gap this size the market was closer 0% of the time", text)

    def test_the_widest_of_several_disagreements_is_named(self):
        text = self.headline(
            planned(1, p_served=0.6, p_elo=0.55, market=0.62, home="DEN", away="UTAH"),
            planned(2, p_served=0.6, p_elo=0.40, market=0.62, home="OKC", away="SA"),
        )
        self.assertIn("on 2 games, most on San Antonio Spurs at Oklahoma City Thunder", text)

    def test_a_disagreement_with_too_few_earlier_games_says_so(self):
        few = snapshot(filler(100) + [(1, None, 0.60, 0.50)] * 10)
        context = ctx.build_decision_context(few, digest(planned(1, p_served=0.6, p_elo=0.5, market=0.62)))
        self.assertIn("too few earlier games", context.headline)

    def test_without_a_disagreement_a_high_confidence_call_carries_its_band_record(self):
        text = self.headline(planned(1, p_served=0.65), planned(2, p_served=0.8, p_elo=0.8, market=0.79))
        self.assertTrue(text.startswith("Boston Celtics 80%: "), text)
        self.assertIn("earlier games where the model gave a side 80 to 90%", text)

    def test_the_most_confident_call_is_the_headline_and_79_percent_is_not_high_confidence(self):
        self.assertTrue(self.headline(planned(1, p_served=0.85), planned(2, p_served=0.9)).startswith("Boston Celtics 90%"))
        self.assertEqual(self.headline(planned(1, p_served=0.79)), ctx.NO_STRONG_CALLS)

    def test_otherwise_there_are_no_strong_calls(self):
        self.assertEqual(self.headline(planned(1, p_served=0.6), planned(2, p_served=0.51)), "No strong calls today")

    def test_the_rules_are_a_table_in_priority_order(self):
        self.assertEqual([rule.name for rule in ctx.HEADLINE_RULES], ["disagreement with a record", "high-confidence call with its band record"])


if __name__ == "__main__":
    unittest.main()
