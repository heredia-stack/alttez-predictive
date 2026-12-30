from __future__ import annotations

import gzip
import hashlib
import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from alttez.evaluation import soccer_backtest as sb
from alttez.nba.evaluate import metrics_by_model
from alttez.snapshot import (
    NBA,
    SOCCER,
    ModelMetrics,
    ModelSpec,
    Snapshot,
    SnapshotError,
    describe_dataset,
    model_columns,
    parse_manifest,
    read_snapshot,
    write_snapshot,
)

COMMITTED = Path(__file__).resolve().parents[1] / "data" / "snapshot"
METRICS = ModelMetrics(n=3, brier=0.5, log_loss=0.9, accuracy=0.5)
SOCCER_MODELS = (
    ModelSpec("base_rate", "base rate", "baseline", model_columns(SOCCER, "base_rate"), False),
    ModelSpec("poisson_raw", "Poisson raw", "candidate", model_columns(SOCCER, "poisson_raw"), True),
)
NBA_MODELS = (
    ModelSpec("p_const", "constant home rate", "baseline", model_columns(NBA, "p_const"), False),
    ModelSpec("p_market", "market close", "market", model_columns(NBA, "p_market"), True),
)


def _soccer_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [0, 1, 2, 3],
            "date": ["2018-01-05", "2018-01-05", "2018-02-01", "2018-03-09"],
            "year": [2018] * 4,
            "home_team": ["Chile", "Peru", "Spain, B", "Japan"],
            "away_team": ["Brazil", "Ecuador", "Italy", "NA"],
            "tournament": ["Friendly"] * 4,
            "neutral": [False, True, False, False],
            "home_score": [1, 0, 2, 2],
            "away_score": [0, 0, 3, 1],
            "outcome": ["H", "D", "A", "H"],
            "elo_home_before": [1500.5, 1490.0, 1710.25, 1620.0],
            "elo_away_before": [1800.0, 1480.0, 1750.0, 1400.125],
            "elo_diff": [-299.5, 10.0, -39.75, 219.875],
            "supported": [True, True, True, False],
            "base_rate_H": [0.45, 0.45, 0.45, 0.45],
            "base_rate_D": [0.25, 0.25, 0.25, 0.25],
            "base_rate_A": [0.3, 0.3, 0.3, 0.3],
            "poisson_raw_H": [0.6, 0.3, 0.2, np.nan],
            "poisson_raw_D": [0.25, 0.4, 0.3, np.nan],
            "poisson_raw_A": [0.15, 0.3, 0.5, np.nan],
        }
    )


def _nba_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [11, 12, 13, 14],
            "game_date": ["2022-10-20", "2022-10-21", "2022-10-21", "2022-10-22"],
            "season": [2023] * 4,
            "season_type": ["regular"] * 4,
            "home_team": ["1", "2", "3", "4"],
            "away_team": ["5", "6", "7", "8"],
            "home_margin": [5, -3, 12, -1],
            "home_win": [1, 0, 1, 0],
            "elo_margin": [2.5, -1.0, 4.0, 0.5],
            "market_margin": [3.0, np.nan, 5.5, np.nan],
            "has_line": [True, False, True, False],
            "p_const": [0.58, 0.58, 0.58, 0.58],
            "p_market": [0.7, np.nan, 0.8, np.nan],
        }
    )


def _reported(models: tuple[ModelSpec, ...], held_out: bool) -> dict[str, dict[str, ModelMetrics]]:
    scope = {m.id: METRICS for m in models}
    return {"all": scope, **({"held_out_2023_2025": scope} if held_out else {})}


def _build(soccer: pd.DataFrame | None = None, nba: pd.DataFrame | None = None) -> Snapshot:
    frames = {SOCCER: _soccer_frame() if soccer is None else soccer, NBA: _nba_frame() if nba is None else nba}
    datasets = (
        describe_dataset(SOCCER, frames[SOCCER], SOCCER_MODELS, _reported(SOCCER_MODELS, True)),
        describe_dataset(NBA, frames[NBA], NBA_MODELS, _reported(NBA_MODELS, False)),
    )
    manifest = parse_manifest(json.dumps(_manifest_dict(datasets)))
    return Snapshot(manifest, frames)


def _manifest_dict(datasets: tuple, **overrides) -> dict:
    manifest = {
        "schema_version": 1,
        "generated_at_utc": "2026-01-02T03:04:05+00:00",
        "git_commit": "a" * 40,
        "seed": 0,
        "n_boot": 2000,
        "pipeline": {
            "soccer": {"refit_days": 1, "window_years": 4, "test_years": [2018], "candidates": ["elo_ordinal"]},
            "nba": {"first_test_season": 2021, "test_seasons": [2023]},
        },
        "sources": [
            {
                "id": "soccer_results",
                "url": "https://example.org/results.csv",
                "license": "CC0 1.0",
                "attribution": "example",
                "retrieved_at_utc": "2026-01-01T00:00:00+00:00",
                "bytes": 10,
                "sha256": "b" * 64,
            }
        ],
        "datasets": [asdict(d) for d in datasets],
    }
    manifest.update(overrides)
    return manifest


def _write_and_read(snapshot: Snapshot) -> Snapshot:
    with TemporaryDirectory() as tmp:
        write_snapshot(snapshot, tmp)
        return read_snapshot(tmp)


def _tampered_read(snapshot: Snapshot, dataset_id: str, edit) -> None:
    """Write ``snapshot``, apply ``edit`` to one CSV's text, fix the manifest hash, then read it."""
    with TemporaryDirectory() as tmp:
        write_snapshot(snapshot, tmp)
        info = snapshot.manifest.dataset(dataset_id)
        path = Path(tmp) / info.file
        text = edit(gzip.decompress(path.read_bytes()).decode("utf-8"))
        payload = gzip.compress(text.encode("utf-8"), mtime=0)
        path.write_bytes(payload)
        manifest = json.loads((Path(tmp) / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["datasets"]:
            if entry["id"] == dataset_id:
                entry["sha256"] = hashlib.sha256(payload).hexdigest()
        (Path(tmp) / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        read_snapshot(tmp)


class RoundTripTests(unittest.TestCase):
    def test_round_trip_keeps_values_and_types(self):
        snapshot = _build()
        loaded = _write_and_read(snapshot)
        soccer = loaded.frames[SOCCER]
        self.assertEqual(soccer["home_team"].tolist(), ["Chile", "Peru", "Spain, B", "Japan"])
        self.assertEqual(soccer["away_team"].iloc[3], "NA")
        self.assertEqual(soccer["supported"].tolist(), [True, True, True, False])
        self.assertTrue(np.isnan(soccer["poisson_raw_H"].iloc[3]))
        self.assertEqual(soccer["date"].iloc[2], pd.Timestamp("2018-02-01"))
        np.testing.assert_allclose(soccer["elo_home_before"], _soccer_frame()["elo_home_before"])
        nba = loaded.frames[NBA]
        self.assertEqual(nba["home_win"].tolist(), [1, 0, 1, 0])
        self.assertEqual(nba["has_line"].tolist(), [True, False, True, False])
        self.assertEqual(loaded.manifest, snapshot.manifest)

    def test_bytes_are_reproducible(self):
        snapshot = _build()
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            write_snapshot(snapshot, a)
            write_snapshot(snapshot, b)
            for name in ("manifest.json", "soccer_matches.csv.gz", "nba_games.csv.gz"):
                self.assertEqual((Path(a) / name).read_bytes(), (Path(b) / name).read_bytes())

    def test_csv_text_follows_the_contract(self):
        with TemporaryDirectory() as tmp:
            write_snapshot(_build(), tmp)
            text = gzip.decompress((Path(tmp) / "soccer_matches.csv.gz").read_bytes()).decode("utf-8")
        self.assertNotIn("\r", text)
        lines = text.split("\n")
        self.assertTrue(lines[0].startswith("match_id,date,year,home_team,away_team,tournament,neutral,"))
        self.assertIn('"Spain, B"', lines[3])
        self.assertTrue(lines[4].endswith(",false,0.45,0.25,0.3,,,"))
        self.assertIn(",true,", lines[2])


class InvariantTests(unittest.TestCase):
    def assertRejects(self, snapshot: Snapshot, *fragments: str, dataset_id: str = SOCCER, edit=None):
        with self.assertRaises(SnapshotError) as caught:
            if edit is None:
                _write_and_read(snapshot)
            else:
                _tampered_read(snapshot, dataset_id, edit)
        for fragment in fragments:
            self.assertIn(fragment, str(caught.exception))

    def test_missing_model_column_is_rejected(self):
        self.assertRejects(
            _build(), "poisson_raw_A", edit=lambda t: t.replace("poisson_raw_A", "poisson_raw_X")
        )

    def test_extra_model_column_is_rejected(self):
        def add_column(text: str) -> str:
            return "\n".join(row + (",extra_H" if i == 0 else ",0.5" if row else "") for i, row in enumerate(text.split("\n")))

        self.assertRejects(_build(), "extra_H", edit=add_column)

    def test_sha256_mismatch_is_rejected(self):
        with TemporaryDirectory() as tmp:
            write_snapshot(_build(), tmp)
            path = Path(tmp) / "soccer_matches.csv.gz"
            path.write_bytes(path.read_bytes() + b"\x00")
            with self.assertRaises(SnapshotError) as caught:
                read_snapshot(tmp)
        self.assertIn("soccer_matches.csv.gz", str(caught.exception))
        self.assertIn("sha256", str(caught.exception))

    def test_row_count_mismatch_is_rejected(self):
        with TemporaryDirectory() as tmp:
            write_snapshot(_build(), tmp)
            path = Path(tmp) / "manifest.json"
            meta = json.loads(path.read_text(encoding="utf-8"))
            meta["datasets"][0]["rows"] += 1
            path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(SnapshotError) as caught:
                read_snapshot(tmp)
        self.assertIn("rows", str(caught.exception))

    def test_soccer_dates_must_not_decrease(self):
        frame = _soccer_frame()
        frame.loc[2, "date"] = "2017-12-31"
        self.assertRejects(_build(soccer=frame), "soccer_matches.csv.gz", "row 2", "date")

    def test_soccer_match_id_must_be_the_row_position(self):
        frame = _soccer_frame()
        frame.loc[3, "match_id"] = 1
        self.assertRejects(_build(soccer=frame), "row 3", "match_id")

    def test_nba_game_id_must_be_unique(self):
        frame = _nba_frame()
        frame.loc[2, "game_id"] = 11
        self.assertRejects(_build(nba=frame), "nba_games.csv.gz", "row 2", "game_id", dataset_id=NBA)

    def test_nba_dates_must_not_decrease(self):
        frame = _nba_frame()
        frame.loc[3, "game_date"] = "2022-10-01"
        self.assertRejects(_build(nba=frame), "row 3", "game_date", dataset_id=NBA)

    def test_soccer_outcome_must_be_h_d_or_a(self):
        frame = _soccer_frame()
        frame.loc[1, "outcome"] = "X"
        self.assertRejects(_build(soccer=frame), "row 1", "outcome")

    def test_soccer_probabilities_must_sum_to_one(self):
        frame = _soccer_frame()
        frame.loc[2, "base_rate_D"] = 0.26
        self.assertRejects(_build(soccer=frame), "row 2", "base_rate", "sum")

    def test_soccer_empty_probability_needs_unsupported_row_and_model_flag(self):
        frame = _soccer_frame()
        frame.loc[1, ["poisson_raw_H", "poisson_raw_D", "poisson_raw_A"]] = np.nan
        self.assertRejects(_build(soccer=frame), "row 1", "poisson_raw")
        frame = _soccer_frame()
        frame.loc[3, ["base_rate_H", "base_rate_D", "base_rate_A"]] = np.nan
        self.assertRejects(_build(soccer=frame), "row 3", "base_rate")

    def test_soccer_partly_empty_probability_is_rejected(self):
        frame = _soccer_frame()
        frame.loc[3, "poisson_raw_D"] = 0.5
        self.assertRejects(_build(soccer=frame), "row 3", "poisson_raw", "some but not all")

    def test_nba_probability_must_be_in_unit_interval(self):
        frame = _nba_frame()
        frame.loc[1, "p_const"] = 1.2
        self.assertRejects(_build(nba=frame), "row 1", "p_const", dataset_id=NBA)

    def test_nba_home_win_must_be_zero_or_one(self):
        frame = _nba_frame()
        frame.loc[0, "home_win"] = 2
        self.assertRejects(_build(nba=frame), "row 0", "home_win", dataset_id=NBA)

    def test_nba_market_probability_must_match_has_line(self):
        frame = _nba_frame()
        frame.loc[1, "p_market"] = 0.5
        self.assertRejects(_build(nba=frame), "row 1", "p_market", "has_line", dataset_id=NBA)
        frame = _nba_frame()
        frame.loc[0, "p_market"] = np.nan
        self.assertRejects(_build(nba=frame), "row 0", "p_market", "has_line", dataset_id=NBA)

    def test_bad_cell_names_file_row_and_column(self):
        self.assertRejects(
            _build(), "soccer_matches.csv.gz", "row 1", "home_score",
            edit=lambda t: t.replace("2018-01-05,2018,Peru,Ecuador,Friendly,true,0,", "2018-01-05,2018,Peru,Ecuador,Friendly,true,zero,"),
        )


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.good = _manifest_dict(_build().manifest.datasets)

    def reject(self, path: str, mutate):
        data = json.loads(json.dumps(self.good))
        mutate(data)
        with self.assertRaises(SnapshotError) as caught:
            parse_manifest(json.dumps(data))
        self.assertIn(path, str(caught.exception))

    def test_good_manifest_parses(self):
        manifest = parse_manifest(json.dumps(self.good))
        self.assertEqual(manifest.dataset(NBA).models[1].role, "market")
        self.assertEqual(manifest.pipeline.soccer.refit_days, 1)

    def test_bad_fields_name_the_field(self):
        self.reject("manifest.schema_version", lambda d: d.update(schema_version=2))
        self.reject("manifest.git_commit", lambda d: d.update(git_commit="abc"))
        self.reject("manifest.seed", lambda d: d.update(seed=-1))
        self.reject("manifest.generated_at_utc", lambda d: d.update(generated_at_utc="yesterday"))
        self.reject("manifest.sources[0].sha256", lambda d: d["sources"][0].update(sha256="xyz"))
        self.reject("manifest.sources[0].bytes", lambda d: d["sources"][0].update(bytes="10"))
        self.reject("manifest.pipeline.soccer.refit_days", lambda d: d["pipeline"]["soccer"].update(refit_days=0))
        self.reject("manifest.datasets[0].models[0].role", lambda d: d["datasets"][0]["models"][0].update(role="served"))
        self.reject("manifest.datasets[1].models[1].requires_support", lambda d: d["datasets"][1]["models"][1].update(requires_support="yes"))
        self.reject("manifest.datasets[0].date_min", lambda d: d["datasets"][0].update(date_min="2018/01/05"))
        self.reject("manifest.datasets[0].reported", lambda d: d["datasets"][0]["reported"].pop("held_out_2023_2025"))
        self.reject("manifest.datasets[0].reported.all.base_rate.brier", lambda d: d["datasets"][0]["reported"]["all"]["base_rate"].update(brier="0.5"))
        self.reject("manifest.datasets[0].models[1].columns", lambda d: d["datasets"][0]["models"][1].update(columns=["poisson_raw"]))
        self.reject("manifest.datasets", lambda d: d["datasets"].pop())
        self.reject("manifest", lambda d: d.update(extra=1))

    def test_invalid_json_is_a_snapshot_error(self):
        with self.assertRaises(SnapshotError):
            parse_manifest("{")


class CommittedSnapshotTests(unittest.TestCase):
    """The committed data reproduces the numbers its manifest reports, with the repo's own metric functions."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot = read_snapshot(COMMITTED)

    def test_soccer_reported_metrics_match_a_recomputation(self):
        frame = self.snapshot.frames[SOCCER]
        info = self.snapshot.manifest.dataset(SOCCER)
        scored = frame[frame["supported"]]
        scopes = {"all": scored, "held_out_2023_2025": scored[scored["year"].between(2023, 2025)]}
        self.assertEqual(set(info.reported), set(scopes))
        for scope, rows in scopes.items():
            outcomes = rows["outcome"].tolist()
            for model_id, expected in info.reported[scope].items():
                got = sb.point_metrics(sb.model_probabilities(rows, model_id), outcomes)
                self.assertEqual(got["n"], expected.n, (scope, model_id))
                for metric in ("brier", "log_loss", "accuracy"):
                    self.assertAlmostEqual(got[metric], getattr(expected, metric), delta=1e-6, msg=(scope, model_id, metric))

    def test_nba_reported_metrics_match_a_recomputation(self):
        frame = self.snapshot.frames[NBA].rename(columns={"home_win": "y"})
        info = self.snapshot.manifest.dataset(NBA)
        scopes = {"all": frame, "lined": frame[frame["has_line"]]}
        self.assertEqual(set(info.reported), set(scopes))
        for scope, rows in scopes.items():
            got = metrics_by_model(rows, [m.id for m in info.models])
            self.assertEqual(set(got), set(info.reported[scope]), scope)
            for model_id, expected in info.reported[scope].items():
                self.assertEqual(got[model_id]["n"], expected.n, (scope, model_id))
                for metric in ("brier", "log_loss", "accuracy"):
                    self.assertAlmostEqual(got[model_id][metric], getattr(expected, metric), delta=1e-6, msg=(scope, model_id, metric))

    def test_every_model_is_reported_on_the_all_scope_where_it_is_defined(self):
        for info in self.snapshot.manifest.datasets:
            expected = {m.id for m in info.models if not (info.id == NBA and m.requires_support)}
            self.assertEqual(set(info.reported["all"]), expected, info.id)


if __name__ == "__main__":
    unittest.main()
