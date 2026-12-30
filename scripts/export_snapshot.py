"""Export the walk-forward predictions of the soccer and NBA pipelines as a data snapshot.

    python scripts/export_snapshot.py [--out data/snapshot] [--cache-dir artifacts/snapshot]
                                      [--raw-cache-dir artifacts/snapshot/raw]

Runs the same walk-forward code as ``scripts/validate_soccer.py --refit-days 1`` and
``scripts/nba_validate.py``, keeps the per-match probabilities, and writes them through
``alttez.snapshot``. Only free public data is used. With a cold ``--raw-cache-dir`` the soccer
part takes about as long as the documented stage-1 reproduction; a warm one takes minutes.
``--seed`` and ``--n-boot`` are recorded as the settings of the validation run the snapshot
belongs to; the point metrics stored in the manifest do not depend on them.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from alttez.evaluation import soccer_backtest as sb
from alttez.nba import data as nba_data
from alttez.nba import evaluate as nba_eval
from alttez.snapshot import (
    DATASET_FILES,
    NBA,
    SOCCER,
    DatasetInfo,
    Manifest,
    ModelMetrics,
    ModelSpec,
    NbaPipeline,
    Pipeline,
    Role,
    Snapshot,
    SoccerPipeline,
    SourceFile,
    describe_dataset,
    model_columns,
    read_snapshot,
    write_snapshot,
)

SOCCER_REFIT_DAYS = 1
SOCCER_BASELINES = ("uniform", "base_rate", "elo_only")
NBA_ROLES: dict[str, Role] = {"p_const": "baseline", "p_vanilla": "baseline", "p_market": "market"}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=_REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def _source(source_id: str, url: str, license_: str, attribution: str, path: Path) -> SourceFile:
    payload = path.read_bytes()
    retrieved = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    return SourceFile(source_id, url, license_, attribution, retrieved, len(payload), hashlib.sha256(payload).hexdigest())


def _metrics(n: int, brier: float, log_loss: float, accuracy: float) -> ModelMetrics:
    return ModelMetrics(int(n), float(brier), float(log_loss), float(accuracy))


def _requires_support(frame: pd.DataFrame, columns: tuple[str, ...]) -> bool:
    return bool(frame[list(columns)].isna().any().any())


def export_soccer(
    cache_dir: Path, raw_cache_dir: Path, workers: int
) -> tuple[pd.DataFrame, tuple[ModelSpec, ...], dict[str, dict[str, ModelMetrics]], SoccerPipeline, SourceFile]:
    csv_path = sb.load_results_csv(cache_dir)
    frame = sb.add_pre_match_elo(sb.prepare_matches(csv_path).frame)
    last_complete = int(frame["year"].max()) - 1
    first = max(sb.FIRST_TEST_YEAR, int(frame["year"].min()) + sb.WINDOW_YEARS + 1)
    test_years = list(range(first, last_complete + 1))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            predictions, _ = sb.walk_forward(
                frame, test_years, window_years=sb.WINDOW_YEARS, refit_days=SOCCER_REFIT_DAYS, map_fn=pool.map, raw_cache_dir=raw_cache_dir
            )
    else:
        predictions, _ = sb.walk_forward(
            frame, test_years, window_years=sb.WINDOW_YEARS, refit_days=SOCCER_REFIT_DAYS, raw_cache_dir=raw_cache_dir
        )

    matches = frame[frame["year"].isin(test_years)].reset_index(drop=True)
    for column in ("date", "home_team", "away_team", "outcome", "elo_diff"):
        if len(matches) != len(predictions) or not (matches[column].to_numpy() == predictions[column].to_numpy()).all():
            raise RuntimeError(f"walk-forward rows do not line up with the match table on {column}")
    columns = {
        "match_id": np.arange(len(predictions)),
        **{c: predictions[c] for c in ("date", "year", "home_team", "away_team", "tournament", "neutral", "home_score", "away_score", "outcome")},
        "elo_home_before": matches["elo_home_before"],
        "elo_away_before": matches["elo_away_before"],
        "elo_diff": predictions["elo_diff"],
        "supported": predictions["supported"],
    }
    for model in sb.MODELS:
        for column in model_columns(SOCCER, model):
            columns[column] = predictions[column]
    out = pd.DataFrame(columns)

    models = tuple(
        ModelSpec(
            m,
            sb.LABELS[m],
            "baseline" if m in SOCCER_BASELINES else "candidate",
            model_columns(SOCCER, m),
            _requires_support(out, model_columns(SOCCER, m)),
        )
        for m in sb.MODELS
    )
    scored = out[out["supported"]]
    scopes = {"all": scored, "held_out_2023_2025": scored[scored["year"].between(2023, 2025)]}
    reported = {
        scope: {
            m: _metrics(**{k: v for k, v in sb.point_metrics(sb.model_probabilities(rows, m), rows["outcome"].tolist()).items() if k in ("n", "brier", "log_loss", "accuracy")})
            for m in sb.MODELS
        }
        for scope, rows in scopes.items()
    }
    pipeline = SoccerPipeline(SOCCER_REFIT_DAYS, sb.WINDOW_YEARS, tuple(test_years), tuple(sb.CANDIDATE_NAMES))
    source = _source("soccer_results", sb.DATA_URL, sb.DATA_LICENSE, "International football results, martj42/international_results", csv_path)
    return out, models, reported, pipeline, source


def export_nba(
    cache_dir: Path, first_test_season: int = nba_eval.FIRST_TEST_SEASON
) -> tuple[pd.DataFrame, tuple[ModelSpec, ...], dict[str, dict[str, ModelMetrics]], NbaPipeline, list[SourceFile]]:
    schedule = nba_data.load_schedule(cache_dir)
    lines = nba_data.load_closing_lines(cache_dir)
    games = nba_data.attach_lines(schedule.games, lines)
    test_seasons = [s for s in schedule.complete_seasons if s >= first_test_season]
    if not test_seasons:
        raise ValueError("no completed NBA test season available")
    folds = nba_eval.walk_forward(games, test_seasons)
    pooled = pd.concat([f.predictions for f in folds], ignore_index=True)

    teams = games.set_index("game_id")[["home_id", "away_id"]].loc[pooled["game_id"]]
    out = pd.DataFrame(
        {
            "game_id": pooled["game_id"],
            "game_date": pooled["game_date"],
            "season": pooled["season"],
            "season_type": [nba_data.SeasonType(int(t)).name.lower() for t in pooled["season_type"]],
            "home_team": teams["home_id"].astype(str).to_numpy(),
            "away_team": teams["away_id"].astype(str).to_numpy(),
            "home_margin": pooled["margin"],
            "home_win": pooled["y"],
            "elo_margin": pooled["elo_margin"],
            "market_margin": pooled["market_margin"],
            "has_line": pooled["p_market"].notna(),
            **{m: pooled[m] for m in nba_eval.REPORTED},
        }
    )
    models = tuple(
        ModelSpec(m, nba_eval.LABELS[m], NBA_ROLES.get(m, "candidate"), model_columns(NBA, m), _requires_support(out, (m,)))
        for m in nba_eval.REPORTED
    )
    scored = pooled.assign(has_line=out["has_line"].to_numpy())
    scopes = {"all": scored, "lined": scored[scored["has_line"]]}
    reported = {
        scope: {m: _metrics(v["n"], v["brier"], v["log_loss"], v["accuracy"]) for m, v in nba_eval.metrics_by_model(rows).items()}
        for scope, rows in scopes.items()
    }
    sources = [
        _source("nba_schedule", nba_data.SCHEDULE_URL, "CC BY 4.0", nba_data.ATTRIBUTION, cache_dir / "schedule.parquet"),
        _source("nba_closing_lines", nba_data.CLOSING_LINES_URL, "CC BY 4.0", nba_data.ATTRIBUTION, cache_dir / "closing_lines.parquet"),
    ]
    return out, models, reported, NbaPipeline(first_test_season, tuple(test_seasons)), sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "data" / "snapshot")
    parser.add_argument("--cache-dir", type=Path, default=_REPO_ROOT / "artifacts" / "snapshot")
    parser.add_argument("--raw-cache-dir", type=Path, default=None, help="soccer raw Poisson cache (default: <cache-dir>/raw)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=10, help="processes used to predict soccer years in parallel")
    args = parser.parse_args(argv)
    raw_cache_dir = args.raw_cache_dir or args.cache_dir / "raw"

    if _git("status", "--porcelain", "--untracked-files=no"):
        print("ERROR: tracked files have uncommitted changes; commit them so git_commit names the code that ran", file=sys.stderr)
        return 2
    commit = _git("rev-parse", "HEAD")

    try:
        started = time.perf_counter()
        nba_frame, nba_models, nba_reported, nba_pipeline, nba_sources = export_nba(args.cache_dir)
        nba_seconds = time.perf_counter() - started
        print(f"nba: {len(nba_frame)} games in {nba_seconds:.1f} s", flush=True)
        started = time.perf_counter()
        soccer_frame, soccer_models, soccer_reported, soccer_pipeline, soccer_source = export_soccer(args.cache_dir, raw_cache_dir, args.workers)
        soccer_seconds = time.perf_counter() - started
        print(f"soccer: {len(soccer_frame)} matches in {soccer_seconds:.1f} s", flush=True)
    except (sb.SoccerDataError, nba_data.NbaDataError) as exc:
        print(f"ERROR: source download failed: {exc}", file=sys.stderr)
        return 2

    datasets: tuple[DatasetInfo, ...] = (
        describe_dataset(SOCCER, soccer_frame, soccer_models, soccer_reported),
        describe_dataset(NBA, nba_frame, nba_models, nba_reported),
    )
    manifest = Manifest(
        schema_version=1,
        generated_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        git_commit=commit,
        seed=args.seed,
        n_boot=args.n_boot,
        pipeline=Pipeline(soccer_pipeline, nba_pipeline),
        sources=(soccer_source, *nba_sources),
        datasets=datasets,
    )
    write_snapshot(Snapshot(manifest, {SOCCER: soccer_frame, NBA: nba_frame}), args.out)
    read_snapshot(args.out)
    for info in datasets:
        size = (args.out / DATASET_FILES[info.id]).stat().st_size
        print(f"{info.file}: {info.rows} rows, {size} bytes, {info.date_min} to {info.date_max}")
    print(f"snapshot written and verified: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
