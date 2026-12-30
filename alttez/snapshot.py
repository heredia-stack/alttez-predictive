"""Data snapshot of the repository's own walk-forward predictions.

The snapshot is three files in one directory: ``manifest.json``, ``soccer_matches.csv.gz``
and ``nba_games.csv.gz``. The CSV files hold one row per scored match or game with the
probability every model gave it, so the reported numbers and every chart can be recomputed
without a database or a download. This module owns the file shape: it encodes the frames,
parses the manifest, and checks every invariant when reading. It does not import a model,
a pipeline, a network library or a plotting library.

``requires_support`` marks a model that is defined only where the dataset's support flag is
true: ``supported`` for soccer, ``has_line`` for NBA. A soccer model that requires support
may be empty on unsupported rows; an NBA one is empty exactly where ``has_line`` is false.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
SOCCER = "soccer"
NBA = "nba"
DATASET_IDS = (SOCCER, NBA)
MANIFEST_FILE = "manifest.json"
DATASET_FILES = {SOCCER: "soccer_matches.csv.gz", NBA: "nba_games.csv.gz"}
CLASSES = ("H", "D", "A")
ROLES = ("baseline", "candidate", "market")
REPORTED_METRICS = ("brier", "log_loss", "accuracy")
REQUIRED_SCOPES = {SOCCER: ("all", "held_out_2023_2025"), NBA: ("all",)}
FLOAT_FORMAT = "%.9g"
SUM_TOLERANCE = 1e-6

Role = Literal["baseline", "candidate", "market"]
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_SHA = re.compile(r"[0-9a-f]{40}")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_]+")


class SnapshotError(ValueError):
    """A snapshot file or manifest field broke the contract; the message names where."""


@dataclass(frozen=True, slots=True)
class SourceFile:
    id: str
    url: str
    license: str
    attribution: str
    retrieved_at_utc: str
    bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    label: str
    role: Role
    columns: tuple[str, ...]
    requires_support: bool


@dataclass(frozen=True, slots=True)
class ModelMetrics:
    n: int
    brier: float
    log_loss: float
    accuracy: float


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    id: str
    file: str
    sha256: str
    rows: int
    date_min: str
    date_max: str
    models: tuple[ModelSpec, ...]
    reported: Mapping[str, Mapping[str, ModelMetrics]]


@dataclass(frozen=True, slots=True)
class SoccerPipeline:
    refit_days: int
    window_years: int
    test_years: tuple[int, ...]
    candidates: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NbaPipeline:
    first_test_season: int
    test_seasons: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Pipeline:
    soccer: SoccerPipeline
    nba: NbaPipeline


@dataclass(frozen=True, slots=True)
class Manifest:
    schema_version: int
    generated_at_utc: str
    git_commit: str
    seed: int
    n_boot: int
    pipeline: Pipeline
    sources: tuple[SourceFile, ...]
    datasets: tuple[DatasetInfo, ...]

    def dataset(self, dataset_id: str) -> DatasetInfo:
        for info in self.datasets:
            if info.id == dataset_id:
                return info
        raise KeyError(dataset_id)


@dataclass(frozen=True, slots=True)
class Snapshot:
    manifest: Manifest
    frames: Mapping[str, pd.DataFrame]


class _Column(NamedTuple):
    name: str
    kind: Literal["int", "float", "bool", "str", "date"]


_FIXED_COLUMNS: dict[str, tuple[_Column, ...]] = {
    SOCCER: (
        _Column("match_id", "int"),
        _Column("date", "date"),
        _Column("year", "int"),
        _Column("home_team", "str"),
        _Column("away_team", "str"),
        _Column("tournament", "str"),
        _Column("neutral", "bool"),
        _Column("home_score", "int"),
        _Column("away_score", "int"),
        _Column("outcome", "str"),
        _Column("elo_home_before", "float"),
        _Column("elo_away_before", "float"),
        _Column("elo_diff", "float"),
        _Column("supported", "bool"),
    ),
    NBA: (
        _Column("game_id", "int"),
        _Column("game_date", "date"),
        _Column("season", "int"),
        _Column("season_type", "str"),
        _Column("home_team", "str"),
        _Column("away_team", "str"),
        _Column("home_margin", "int"),
        _Column("home_win", "int"),
        _Column("elo_margin", "float"),
        _Column("market_margin", "float"),
        _Column("has_line", "bool"),
    ),
}
_ID_COLUMN = {SOCCER: "match_id", NBA: "game_id"}
_DATE_COLUMN = {SOCCER: "date", NBA: "game_date"}
_SUPPORT_COLUMN = {SOCCER: "supported", NBA: "has_line"}


def model_columns(dataset_id: str, model_id: str) -> tuple[str, ...]:
    """The columns one model owns: ``m_H, m_D, m_A`` for soccer, ``m`` for NBA."""
    if dataset_id == SOCCER:
        return tuple(f"{model_id}_{cls}" for cls in CLASSES)
    return (model_id,)


def _schema(info: DatasetInfo) -> tuple[_Column, ...]:
    models = tuple(_Column(column, "float") for model in info.models for column in model.columns)
    return (*_FIXED_COLUMNS[info.id], *models)


def _fail(path: str, reason: str) -> SnapshotError:
    return SnapshotError(f"{path}: {reason}")


def _first_bad(mask: np.ndarray) -> int:
    return int(np.flatnonzero(mask)[0])


def _encode_frame(frame: pd.DataFrame, info: DatasetInfo) -> bytes:
    schema = _schema(info)
    missing = [c.name for c in schema if c.name not in frame.columns]
    if missing:
        raise _fail(info.file, f"frame lacks columns {missing}")
    out: dict[str, pd.Series] = {}
    for column in schema:
        series = frame[column.name].reset_index(drop=True)
        if column.kind == "date":
            series = pd.to_datetime(series).dt.strftime("%Y-%m-%d")
        elif column.kind == "bool":
            series = series.astype(bool).map({True: "true", False: "false"})
        elif column.kind == "int":
            series = series.astype("int64")
        elif column.kind == "float":
            series = series.astype("float64")
        out[column.name] = series
    text = pd.DataFrame(out).to_csv(index=False, float_format=FLOAT_FORMAT, na_rep="", lineterminator="\n")
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0) as handle:
        handle.write(text.encode("utf-8"))
    return buffer.getvalue()


def describe_dataset(
    dataset_id: str,
    frame: pd.DataFrame,
    models: Sequence[ModelSpec],
    reported: Mapping[str, Mapping[str, ModelMetrics]],
) -> DatasetInfo:
    """Manifest entry for ``frame``: file name, hash, row count and date range come from the encoded bytes."""
    draft = DatasetInfo(dataset_id, DATASET_FILES[dataset_id], "", len(frame), "", "", tuple(models), reported)
    dates = pd.to_datetime(frame[_DATE_COLUMN[dataset_id]])
    return replace(
        draft,
        sha256=hashlib.sha256(_encode_frame(frame, draft)).hexdigest(),
        date_min=dates.min().date().isoformat(),
        date_max=dates.max().date().isoformat(),
    )


def write_snapshot(snapshot: Snapshot, directory: Path | str) -> None:
    """Write the manifest and both CSV files; the bytes are reproducible for the same frames."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for info in snapshot.manifest.datasets:
        payload = _encode_frame(snapshot.frames[info.id], info)
        if hashlib.sha256(payload).hexdigest() != info.sha256 or len(snapshot.frames[info.id]) != info.rows:
            raise _fail(info.file, "the frame does not match the manifest entry; build the entry with describe_dataset")
        (directory / info.file).write_bytes(payload)
    text = json.dumps(asdict(snapshot.manifest), indent=2, ensure_ascii=False) + "\n"
    (directory / MANIFEST_FILE).write_bytes(text.encode("utf-8"))


def _decode_frame(payload: bytes, info: DatasetInfo) -> pd.DataFrame:
    try:
        text = gzip.decompress(payload).decode("utf-8")
    except (OSError, EOFError, UnicodeDecodeError) as exc:
        raise _fail(info.file, f"not a gzip UTF-8 file: {exc}") from exc
    raw = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_values=[""], lineterminator="\n")
    schema = _schema(info)
    expected = [c.name for c in schema]
    missing = [c for c in expected if c not in raw.columns]
    extra = [c for c in raw.columns if c not in expected]
    if missing:
        raise _fail(info.file, f"missing columns {missing}")
    if extra:
        raise _fail(info.file, f"columns {extra} are not in the manifest")
    if list(raw.columns) != expected:
        raise _fail(info.file, f"columns are out of order, expected {expected}")
    return pd.DataFrame({column.name: _convert(raw[column.name], column, info.file) for column in schema})


def _convert(raw: pd.Series, column: _Column, file: str) -> pd.Series:
    def bad(mask: np.ndarray, reason: str) -> SnapshotError:
        row = _first_bad(mask)
        return _fail(file, f"row {row}, column {column.name}: {reason} (got {raw.iloc[row]!r})")

    empty = raw.isna().to_numpy()
    if column.kind == "float":
        values = pd.to_numeric(raw, errors="coerce")
        unreadable = values.isna().to_numpy() & ~empty
        if unreadable.any():
            raise bad(unreadable, "not a number")
        return values.astype("float64")
    if empty.any():
        raise bad(empty, "empty cell")
    if column.kind == "str":
        return raw
    if column.kind == "date":
        values = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
        if values.isna().any():
            raise bad(values.isna().to_numpy(), "not an ISO date")
        return values
    if column.kind == "bool":
        values = raw.map({"true": True, "false": False})
        if values.isna().any():
            raise bad(values.isna().to_numpy(), "not true or false")
        return values.astype(bool)
    values = pd.to_numeric(raw, errors="coerce")
    if values.isna().any() or (values % 1 != 0).any():
        raise bad(values.isna().to_numpy() | (values % 1 != 0).to_numpy(), "not an integer")
    return values.astype("int64")


def _check_frame(frame: pd.DataFrame, info: DatasetInfo) -> None:
    file = info.file
    id_column, date_column = _ID_COLUMN[info.id], _DATE_COLUMN[info.id]
    dates = frame[date_column].to_numpy("datetime64[ns]")
    if len(frame) > 1 and (dates[1:] < dates[:-1]).any():
        raise _fail(file, f"row {_first_bad(np.append(False, dates[1:] < dates[:-1]))}, column {date_column}: dates must not decrease")
    ids = frame[id_column]
    if info.id == SOCCER and (ids.to_numpy() != np.arange(len(frame))).any():
        raise _fail(file, f"row {_first_bad(ids.to_numpy() != np.arange(len(frame)))}, column {id_column}: must equal the 0-based row position")
    duplicated = ids.duplicated().to_numpy()
    if duplicated.any():
        raise _fail(file, f"row {_first_bad(duplicated)}, column {id_column}: duplicate id")
    (_check_soccer if info.id == SOCCER else _check_nba)(frame, info)


def _check_soccer(frame: pd.DataFrame, info: DatasetInfo) -> None:
    outcome_bad = ~frame["outcome"].isin(CLASSES).to_numpy()
    if outcome_bad.any():
        raise _fail(info.file, f"row {_first_bad(outcome_bad)}, column outcome: must be one of {CLASSES}")
    supported = frame["supported"].to_numpy(bool)
    for model in info.models:
        probs = frame[list(model.columns)].to_numpy(float)
        empty = np.isnan(probs)
        partial = empty.any(axis=1) & ~empty.all(axis=1)
        if partial.any():
            raise _fail(info.file, f"row {_first_bad(partial)}, model {model.id}: some but not all of H, D, A are empty")
        missing = empty.all(axis=1)
        unexpected = missing & ~(~supported & model.requires_support)
        if unexpected.any():
            raise _fail(info.file, f"row {_first_bad(unexpected)}, model {model.id}: probability is empty where the model must have one")
        present = ~missing
        out_of_range = present & ((probs < 0).any(axis=1) | (probs > 1).any(axis=1))
        if out_of_range.any():
            raise _fail(info.file, f"row {_first_bad(out_of_range)}, model {model.id}: probability outside [0, 1]")
        off_sum = present & (np.abs(np.nansum(probs, axis=1) - 1.0) > SUM_TOLERANCE)
        if off_sum.any():
            raise _fail(info.file, f"row {_first_bad(off_sum)}, model {model.id}: H + D + A does not sum to 1")


def _check_nba(frame: pd.DataFrame, info: DatasetInfo) -> None:
    win_bad = ~frame["home_win"].isin((0, 1)).to_numpy()
    if win_bad.any():
        raise _fail(info.file, f"row {_first_bad(win_bad)}, column home_win: must be 0 or 1")
    has_line = frame["has_line"].to_numpy(bool)
    for model in info.models:
        column = model.columns[0]
        values = frame[column].to_numpy(float)
        missing = np.isnan(values)
        mismatch = missing != ~has_line if model.requires_support else missing
        if mismatch.any():
            raise _fail(info.file, f"row {_first_bad(mismatch)}, column {column}: must be empty exactly when has_line is false")
        out_of_range = ~missing & ((values < 0) | (values > 1))
        if out_of_range.any():
            raise _fail(info.file, f"row {_first_bad(out_of_range)}, column {column}: probability outside [0, 1]")


def read_snapshot(directory: Path | str) -> Snapshot:
    """Read and verify a snapshot directory; any broken invariant raises :class:`SnapshotError`."""
    directory = Path(directory)
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.is_file():
        raise _fail(str(manifest_path), "file not found")
    manifest = parse_manifest(manifest_path.read_text(encoding="utf-8"))
    frames: dict[str, pd.DataFrame] = {}
    for info in manifest.datasets:
        path = directory / info.file
        if not path.is_file():
            raise _fail(info.file, "file not found")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != info.sha256:
            raise _fail(info.file, "sha256 differs from the manifest")
        frame = _decode_frame(payload, info)
        if len(frame) != info.rows:
            raise _fail(info.file, f"has {len(frame)} rows, the manifest says {info.rows}")
        _check_frame(frame, info)
        dates = frame[_DATE_COLUMN[info.id]]
        if (dates.min().date().isoformat(), dates.max().date().isoformat()) != (info.date_min, info.date_max):
            raise _fail(info.file, "date range differs from the manifest")
        frames[info.id] = frame
    return Snapshot(manifest, frames)


def _mapping(value: Any, path: str, keys: Sequence[str]) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise _fail(path, "must be an object")
    missing = [k for k in keys if k not in value]
    extra = [k for k in value if k not in keys]
    if missing:
        raise _fail(path, f"missing field {missing[0]}")
    if extra:
        raise _fail(path, f"unknown field {extra[0]}")
    return value


def _dict(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(path, "must be an object")
    return value


def _list(value: Any, path: str, *, non_empty: bool = True) -> list[Any]:
    if not isinstance(value, list) or (non_empty and not value):
        raise _fail(path, "must be a non-empty list" if non_empty else "must be a list")
    return value


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _fail(path, f"must be an integer >= {minimum}")
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise _fail(path, "must be a finite number")
    return float(value)


def _text(value: Any, path: str, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not value or (pattern is not None and not pattern.fullmatch(value)):
        raise _fail(path, "must be a non-empty string" if pattern is None else f"must match {pattern.pattern}")
    return value


def _timestamp(value: Any, path: str) -> str:
    text = _text(value, path)
    try:
        datetime.fromisoformat(text)
    except ValueError as exc:
        raise _fail(path, "must be an ISO 8601 timestamp") from exc
    return text


def _date(value: Any, path: str) -> str:
    text = _text(value, path)
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise _fail(path, "must be an ISO date YYYY-MM-DD") from exc
    return text


def _flag(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(path, "must be true or false")
    return value


def _ints(value: Any, path: str) -> tuple[int, ...]:
    return tuple(_integer(v, f"{path}[{i}]") for i, v in enumerate(_list(value, path)))


def _parse_source(value: Any, path: str) -> SourceFile:
    d = _mapping(value, path, ("id", "url", "license", "attribution", "retrieved_at_utc", "bytes", "sha256"))
    return SourceFile(
        id=_text(d["id"], f"{path}.id", _IDENTIFIER),
        url=_text(d["url"], f"{path}.url"),
        license=_text(d["license"], f"{path}.license"),
        attribution=_text(d["attribution"], f"{path}.attribution"),
        retrieved_at_utc=_timestamp(d["retrieved_at_utc"], f"{path}.retrieved_at_utc"),
        bytes=_integer(d["bytes"], f"{path}.bytes", minimum=1),
        sha256=_text(d["sha256"], f"{path}.sha256", _SHA256),
    )


def _parse_model(value: Any, path: str, dataset_id: str) -> ModelSpec:
    d = _mapping(value, path, ("id", "label", "role", "columns", "requires_support"))
    model_id = _text(d["id"], f"{path}.id", _IDENTIFIER)
    role = _text(d["role"], f"{path}.role")
    if role not in ROLES:
        raise _fail(f"{path}.role", f"must be one of {ROLES}")
    columns = tuple(_text(c, f"{path}.columns[{i}]") for i, c in enumerate(_list(d["columns"], f"{path}.columns")))
    if columns != model_columns(dataset_id, model_id):
        raise _fail(f"{path}.columns", f"must be {list(model_columns(dataset_id, model_id))}")
    return ModelSpec(model_id, _text(d["label"], f"{path}.label"), cast("Role", role), columns, _flag(d["requires_support"], f"{path}.requires_support"))


def _parse_metrics(value: Any, path: str) -> ModelMetrics:
    d = _mapping(value, path, ("n", "brier", "log_loss", "accuracy"))
    return ModelMetrics(_integer(d["n"], f"{path}.n", minimum=1), *(_number(d[k], f"{path}.{k}") for k in REPORTED_METRICS))


def _parse_dataset(value: Any, path: str) -> DatasetInfo:
    d = _mapping(value, path, ("id", "file", "sha256", "rows", "date_min", "date_max", "models", "reported"))
    dataset_id = _text(d["id"], f"{path}.id")
    if dataset_id not in DATASET_IDS:
        raise _fail(f"{path}.id", f"must be one of {DATASET_IDS}")
    if d["file"] != DATASET_FILES[dataset_id]:
        raise _fail(f"{path}.file", f"must be {DATASET_FILES[dataset_id]}")
    models = tuple(_parse_model(m, f"{path}.models[{i}]", dataset_id) for i, m in enumerate(_list(d["models"], f"{path}.models")))
    ids = [m.id for m in models]
    if len(set(ids)) != len(ids):
        raise _fail(f"{path}.models", "model ids must be unique")
    reported_raw = _dict(d["reported"], f"{path}.reported")
    for scope in REQUIRED_SCOPES[dataset_id]:
        if scope not in reported_raw:
            raise _fail(f"{path}.reported", f"missing scope {scope}")
    reported: dict[str, dict[str, ModelMetrics]] = {}
    for scope, per_model in reported_raw.items():
        scope_path = f"{path}.reported.{scope}"
        per_model = _dict(per_model, scope_path)
        unknown = [m for m in per_model if m not in ids]
        if unknown or not per_model:
            raise _fail(scope_path, f"model ids must be listed in {path}.models, got {unknown or 'none'}")
        reported[scope] = {m: _parse_metrics(v, f"{scope_path}.{m}") for m, v in per_model.items()}
    rows = _integer(d["rows"], f"{path}.rows", minimum=1)
    return DatasetInfo(
        dataset_id,
        DATASET_FILES[dataset_id],
        _text(d["sha256"], f"{path}.sha256", _SHA256),
        rows,
        _date(d["date_min"], f"{path}.date_min"),
        _date(d["date_max"], f"{path}.date_max"),
        models,
        reported,
    )


def parse_manifest(text: str) -> Manifest:
    """Parse ``manifest.json``; a bad or missing field raises :class:`SnapshotError` naming its path."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _fail("manifest", f"not valid JSON: {exc}") from exc
    d = _mapping(raw, "manifest", ("schema_version", "generated_at_utc", "git_commit", "seed", "n_boot", "pipeline", "sources", "datasets"))
    if d["schema_version"] != SCHEMA_VERSION or isinstance(d["schema_version"], bool):
        raise _fail("manifest.schema_version", f"must be {SCHEMA_VERSION}")
    pipeline = _mapping(d["pipeline"], "manifest.pipeline", ("soccer", "nba"))
    soccer = _mapping(pipeline["soccer"], "manifest.pipeline.soccer", ("refit_days", "window_years", "test_years", "candidates"))
    nba = _mapping(pipeline["nba"], "manifest.pipeline.nba", ("first_test_season", "test_seasons"))
    candidates = tuple(_text(c, f"manifest.pipeline.soccer.candidates[{i}]") for i, c in enumerate(_list(soccer["candidates"], "manifest.pipeline.soccer.candidates")))
    datasets = tuple(_parse_dataset(v, f"manifest.datasets[{i}]") for i, v in enumerate(_list(d["datasets"], "manifest.datasets")))
    if sorted(info.id for info in datasets) != sorted(DATASET_IDS):
        raise _fail("manifest.datasets", f"must hold exactly the datasets {list(DATASET_IDS)}")
    sources = tuple(_parse_source(v, f"manifest.sources[{i}]") for i, v in enumerate(_list(d["sources"], "manifest.sources")))
    return Manifest(
        schema_version=SCHEMA_VERSION,
        generated_at_utc=_timestamp(d["generated_at_utc"], "manifest.generated_at_utc"),
        git_commit=_text(d["git_commit"], "manifest.git_commit", _GIT_SHA),
        seed=_integer(d["seed"], "manifest.seed"),
        n_boot=_integer(d["n_boot"], "manifest.n_boot", minimum=1),
        pipeline=Pipeline(
            SoccerPipeline(
                _integer(soccer["refit_days"], "manifest.pipeline.soccer.refit_days", minimum=1),
                _integer(soccer["window_years"], "manifest.pipeline.soccer.window_years", minimum=1),
                _ints(soccer["test_years"], "manifest.pipeline.soccer.test_years"),
                candidates,
            ),
            NbaPipeline(
                _integer(nba["first_test_season"], "manifest.pipeline.nba.first_test_season"),
                _ints(nba["test_seasons"], "manifest.pipeline.nba.test_seasons"),
            ),
        ),
        sources=sources,
        datasets=datasets,
    )
