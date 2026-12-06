"""Read-only readers and profilers for tabular formats (CSV, Excel, JSON, Parquet).

Nothing here assumes column names: every column, dtype and statistic is
discovered from the file. Readers raise on failure; callers record errors.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import warnings
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd

from src.data.loaders.formats import full_suffix
from src.utils.formatting import to_python, truncate

TEXT_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


# =============================================================================
# CSV
# =============================================================================
def _open_binary(path: Path):
    return gzip.open(path, "rb") if full_suffix(path).endswith(".gz") else open(path, "rb")


def sniff_text_table(path: Path, sniff_bytes: int = 65536, encoding: str | None = None) -> tuple[str, str]:
    """Detect (encoding, delimiter) of a delimited text file from its first bytes.

    If ``encoding`` is given (read override) it is used instead of being detected.
    """
    with _open_binary(path) as fh:
        raw = fh.read(sniff_bytes)
    if len(raw) == sniff_bytes and b"\n" in raw:
        raw = raw[: raw.rfind(b"\n") + 1]  # avoid cutting a multi-byte character
    text = None
    if encoding:
        text = raw.decode(encoding, errors="replace")
    else:
        encoding = "latin-1"
        for enc in TEXT_ENCODINGS:
            try:
                text = raw.decode(enc)
                encoding = enc
                break
            except UnicodeDecodeError:
                continue
    if text is None:
        text = raw.decode("latin-1")
    if full_suffix(path).startswith(".tsv"):
        return encoding, "\t"
    try:
        delimiter = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    return encoding, delimiter


def _csv_read_kwargs(path: Path, options: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build pandas.read_csv kwargs: auto-detected values, then read overrides on top."""
    from src.data.read_config import CSV_OPTIONS, pandas_kwargs

    options = options or {}
    detected_encoding, detected_sep = sniff_text_table(path, encoding=options.get("encoding"))
    kwargs: dict[str, Any] = {"sep": detected_sep, "encoding": detected_encoding, "low_memory": False}
    kwargs.update(pandas_kwargs(options, CSV_OPTIONS))
    meta: dict[str, Any] = {"encoding": kwargs["encoding"], "delimiter": kwargs["sep"], "notes": [],
                            "overrides_applied": {k: v for k, v in options.items() if k in CSV_OPTIONS}}
    ignored = sorted(set(options) - CSV_OPTIONS)
    if ignored:
        meta["notes"].append(f"Read options not applicable to CSV were ignored: {ignored}")
    return kwargs, meta


def read_csv(path: Path, nrows: int | None = None,
             options: dict[str, Any] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read a CSV/TSV (optionally only ``nrows`` rows). Returns (df, read_meta).

    ``options`` are per-dataset read overrides (see configs/read_overrides.yaml).
    """
    kwargs, meta = _csv_read_kwargs(path, options)
    try:
        df = pd.read_csv(path, nrows=nrows, **kwargs)
    except pd.errors.ParserError as exc:
        meta["notes"].append(f"Malformed lines were skipped while reading (parser said: {truncate(exc, 160)})")
        df = pd.read_csv(path, nrows=nrows, on_bad_lines="skip", **kwargs)
    return df, meta


def profile_large_csv(path: Path, chunk_rows: int, sample_rows: int = 5,
                      cell_width: int = 60,
                      options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Profile a large CSV chunk by chunk. Returns (profile, read_meta).

    If a malformed line is found, profiling restarts in skip-bad-lines mode and
    this is recorded in the notes.
    """
    kwargs, meta = _csv_read_kwargs(path, options)
    kwargs["chunksize"] = chunk_rows
    try:
        profile = profile_chunks(pd.read_csv(path, **kwargs), sample_rows, cell_width)
    except pd.errors.ParserError as exc:
        meta["notes"].append(f"Malformed lines were skipped while reading (parser said: {truncate(exc, 160)})")
        profile = profile_chunks(pd.read_csv(path, on_bad_lines="skip", **kwargs), sample_rows, cell_width)
    return profile, meta


# =============================================================================
# Excel
# =============================================================================
def _select_sheets(names: list[str], sheet: Any) -> list[str]:
    """Resolve a 'sheet' override (name / 0-based index / list) to sheet names."""
    wanted = sheet if isinstance(sheet, list) else [sheet]
    selected = []
    for item in wanted:
        if isinstance(item, int):
            if not 0 <= item < len(names):
                raise ValueError(f"Sheet index {item} does not exist; workbook sheets: {names}")
            selected.append(names[item])
        elif str(item) in names:
            selected.append(str(item))
        else:
            raise ValueError(f"Sheet '{item}' not found; workbook sheets: {names}")
    return selected


def read_excel_sheets(path: Path, nrows: int | None = None, max_sheets: int = 25,
                      options: dict[str, Any] | None = None) -> tuple[list[tuple[str, pd.DataFrame]], list[str]]:
    """Read up to ``max_sheets`` sheets (or the sheets chosen by a 'sheet' override).

    Returns ([(sheet_name, df)], all_sheet_names).
    """
    from src.data.read_config import EXCEL_OPTIONS, pandas_kwargs

    options = options or {}
    kwargs = pandas_kwargs(options, EXCEL_OPTIONS)
    with pd.ExcelFile(path) as xls:
        names = [str(n) for n in xls.sheet_names]
        chosen = _select_sheets(names, options["sheet"]) if "sheet" in options else names[:max_sheets]
        frames = [(name, xls.parse(name, nrows=nrows, **kwargs)) for name in chosen]
    return frames, names


# =============================================================================
# JSON
# =============================================================================
def _load_json_text(path: Path) -> Any:
    last_error: Exception | None = None
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with path.open("r", encoding=enc) as fh:
                return json.load(fh)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error  # type: ignore[misc]


def _find_record_list(obj: Any, path: str = "$", depth: int = 0) -> tuple[list | None, str | None]:
    """Locate the largest list-of-objects inside a JSON document (max depth 4)."""
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj[:100]):
        return obj, path
    best: tuple[list | None, str | None] = (None, None)
    if isinstance(obj, dict) and depth < 4:
        for key, value in obj.items():
            found, fpath = _find_record_list(value, f"{path}.{key}", depth + 1)
            if found is not None and (best[0] is None or len(found) > len(best[0])):
                best = (found, fpath)
    return best


def describe_json_structure(obj: Any, depth: int = 0, max_depth: int = 3, max_keys: int = 25) -> Any:
    """Compact, type-only description of a JSON document's shape."""
    if depth >= max_depth:
        return type(obj).__name__
    if isinstance(obj, dict):
        items = list(obj.items())[:max_keys]
        desc = {str(k): describe_json_structure(v, depth + 1, max_depth, max_keys) for k, v in items}
        if len(obj) > max_keys:
            desc["..."] = f"{len(obj) - max_keys} more keys"
        return desc
    if isinstance(obj, list):
        return [f"list[{len(obj)}]", describe_json_structure(obj[0], depth + 1, max_depth, max_keys)] if obj else "list[0]"
    return type(obj).__name__


def read_json(path: Path, nrows: int | None = None) -> dict[str, Any]:
    """Read a JSON / JSON-Lines file.

    Returns a dict with ``form`` in {"records", "jsonl", "geojson", "structure"}
    and, for tabular forms, a ``df`` DataFrame.
    """
    suffix = full_suffix(path)
    if suffix in (".jsonl", ".ndjson"):
        return {"form": "jsonl", "df": pd.read_json(path, lines=True, nrows=nrows)}
    try:
        obj = _load_json_text(path)
    except json.JSONDecodeError:
        # Possibly JSON Lines saved with a .json extension.
        return {"form": "jsonl", "df": pd.read_json(path, lines=True, nrows=nrows),
                "note": "File is not a single JSON document; read as JSON Lines."}
    if isinstance(obj, dict) and obj.get("type") in ("FeatureCollection", "Feature"):
        return {"form": "geojson"}
    records, record_path = _find_record_list(obj)
    if records is not None:
        subset = records[:nrows] if nrows else records
        return {"form": "records", "df": pd.json_normalize(subset, max_level=1),
                "record_path": record_path, "total_records": len(records),
                "structure": describe_json_structure(obj)}
    return {"form": "structure", "structure": describe_json_structure(obj)}


# =============================================================================
# Parquet
# =============================================================================
def parquet_metadata(path: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    schema_meta = pf.schema_arrow.metadata or {}
    return {"num_rows": pf.metadata.num_rows, "num_row_groups": pf.metadata.num_row_groups,
            "geoparquet": b"geo" in schema_meta}


def read_parquet(path: Path, nrows: int | None = None) -> pd.DataFrame:
    import pyarrow.parquet as pq

    if nrows is None:
        return pd.read_parquet(path)
    pf = pq.ParquetFile(path)
    batches = pf.iter_batches(batch_size=min(nrows, 1_000_000))
    first = next(batches, None)
    return first.to_pandas().head(nrows) if first is not None else pd.DataFrame()


def iter_parquet_chunks(path: Path, chunk_rows: int) -> Iterator[pd.DataFrame]:
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=chunk_rows):
        yield batch.to_pandas()


# =============================================================================
# Profiling
# =============================================================================
def count_duplicate_rows(df: pd.DataFrame) -> int:
    """Exact duplicate-row count (falls back to string comparison for unhashable cells)."""
    if df.empty:
        return 0
    try:
        return int(df.duplicated().sum())
    except TypeError:
        return int(df.astype(str).duplicated().sum())


def _safe_nunique(s: pd.Series) -> int:
    try:
        return int(s.nunique(dropna=True))
    except TypeError:
        return int(s.astype(str).nunique(dropna=True))


def _min_max(s: pd.Series) -> tuple[Any, Any]:
    if pd.api.types.is_bool_dtype(s):
        return None, None
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        values = s.dropna()
        if values.empty:
            return None, None
        return to_python(values.min()), to_python(values.max())
    return None, None


def sample_records(df: pd.DataFrame, n: int, width: int = 60) -> list[dict[str, str]]:
    """First ``n`` rows as {column: truncated string}."""
    return [{str(k): truncate(v, width) for k, v in row.items()}
            for row in df.head(n).to_dict(orient="records")]


_DIGIT_RUN = re.compile(r"\d+")
_LETTER_RUN = re.compile(r"[A-Za-z]+")


def _date_signature(value: str) -> str:
    """Shape of a date string: 1-2 digit runs -> '9', longer runs -> 'Y', letters -> 'a'.

    '05/01/2024' and '5/1/2024' -> '9/9/Y';  '2024-01-05' -> 'Y-9-9';  '5 Jan 2024' -> '9 a Y'.
    """
    # Letters first, so the 'Y' placeholder for long digit runs is not itself rewritten.
    sig = _LETTER_RUN.sub("a", value.strip())
    return _DIGIT_RUN.sub(lambda m: "9" if len(m.group()) <= 2 else "Y", sig)


def _parse_ratio(values: pd.Series) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(pd.to_datetime(values, errors="coerce", format="mixed").notna().mean())


def date_format_profile(s: pd.Series, probe: int = 200) -> dict[str, Any] | None:
    """Describe the textual date format(s) of an object column, or None if it is not date-like.

    Reports format signatures and day/month order evidence: a first number > 12
    proves day-first, a second number > 12 proves month-first.
    """
    if s.dtype != object:
        return None
    values = s.dropna().astype(str).str.strip()
    values = values[values != ""].head(probe)
    if values.empty or values.str.contains(r"\d").mean() < 0.9:
        return None
    if pd.to_numeric(values, errors="coerce").notna().mean() > 0.9:  # plain numbers, not dates
        return None
    if _parse_ratio(values.head(20)) < 0.5:  # cheap early exit for non-date text
        return None
    parsed_ratio = _parse_ratio(values)
    if parsed_ratio < 0.9:
        return None
    day_first = month_first = 0
    for v in values:
        nums = _DIGIT_RUN.findall(v)
        if len(nums) >= 2 and len(nums[0]) <= 2 and len(nums[1]) <= 2:
            a, b = int(nums[0]), int(nums[1])
            day_first += a > 12
            month_first += b > 12
    if day_first and month_first:
        order = "conflicting"
    elif day_first:
        order = "day-first"
    elif month_first:
        order = "month-first"
    else:
        order = "undetermined"
    signatures = values.map(_date_signature).value_counts()
    return {"signatures": {str(k): int(v) for k, v in signatures.items()}, "order": order,
            "parse_ratio": round(float(parsed_ratio), 4), "values_probed": int(len(values))}


def header_row_suspect(df: pd.DataFrame) -> bool:
    """True if most column names look auto-generated (header probably not on row 1)."""
    cols = [str(c) for c in df.columns]
    return bool(cols) and sum(c.startswith("Unnamed:") for c in cols) / len(cols) >= 0.5


def profile_dataframe(df: pd.DataFrame, sample_rows: int = 5, cell_width: int = 60) -> dict[str, Any]:
    """Full in-memory profile of a DataFrame."""
    n_rows = len(df)
    columns = []
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        vmin, vmax = _min_max(s)
        columns.append({
            "name": str(col),
            "dtype": str(s.dtype),
            "missing": missing,
            "missing_pct": round(100 * missing / n_rows, 2) if n_rows else 0.0,
            "unique": _safe_nunique(s),
            "min": vmin,
            "max": vmax,
            "date_format": date_format_profile(s),
        })
    profile = {
        "n_rows": n_rows,
        "n_columns": df.shape[1],
        "columns": columns,
        "duplicate_rows": count_duplicate_rows(df),
        "duplicate_method": "exact",
        "sample": sample_records(df, sample_rows, cell_width),
        "notes": [],
    }
    if header_row_suspect(df):
        profile["notes"].append(
            "Most column names are 'Unnamed: N' - the header may not be on the first row "
            "(common in government spreadsheets). Check the file manually.")
    return profile


class ChunkProfiler:
    """Incrementally profiles a table that is too large to load at once.

    Duplicates are counted with 64-bit row hashes (approximate but memory-safe).
    """

    def __init__(self, sample_rows: int = 5, cell_width: int = 60) -> None:
        self.sample_rows, self.cell_width = sample_rows, cell_width
        self.n_rows = 0
        self.columns: list[str] = []
        self.missing: pd.Series | None = None
        self.dtypes: dict[str, set[str]] = {}
        self.mins: dict[str, Any] = {}
        self.maxs: dict[str, Any] = {}
        self.hashes: list[np.ndarray] = []
        self.sample: pd.DataFrame | None = None
        self.date_formats: dict[str, Any] = {}

    def add(self, chunk: pd.DataFrame) -> None:
        if self.sample is None:
            self.sample = chunk.head(self.sample_rows)
            self.columns = [str(c) for c in chunk.columns]
            # Date formats are characterised from the first chunk.
            self.date_formats = {str(c): date_format_profile(chunk[c]) for c in chunk.columns}
        self.n_rows += len(chunk)
        miss = chunk.isna().sum()
        self.missing = miss if self.missing is None else self.missing.add(miss, fill_value=0)
        for col in chunk.columns:
            s = chunk[col]
            self.dtypes.setdefault(str(col), set()).add(str(s.dtype))
            lo, hi = _min_max(s)
            if lo is not None:
                key = str(col)
                try:
                    self.mins[key] = lo if key not in self.mins else min(self.mins[key], lo)
                    self.maxs[key] = hi if key not in self.maxs else max(self.maxs[key], hi)
                except TypeError:  # dtype changed between chunks
                    pass
        try:
            hashed = pd.util.hash_pandas_object(chunk, index=False)
        except TypeError:
            hashed = pd.util.hash_pandas_object(chunk.astype(str), index=False)
        self.hashes.append(hashed.to_numpy())

    def result(self) -> dict[str, Any]:
        all_hashes = np.concatenate(self.hashes) if self.hashes else np.array([], dtype="uint64")
        duplicates = int(len(all_hashes) - len(np.unique(all_hashes)))
        columns, notes = [], []
        for col in self.columns:
            missing = int(self.missing.get(col, 0)) if self.missing is not None else 0
            dtypes = sorted(self.dtypes.get(col, set()))
            if len(dtypes) > 1:
                notes.append(f"Column '{col}' was parsed with different dtypes across chunks: {dtypes}")
            columns.append({
                "name": col, "dtype": " / ".join(dtypes), "missing": missing,
                "missing_pct": round(100 * missing / self.n_rows, 2) if self.n_rows else 0.0,
                "unique": None, "min": self.mins.get(col), "max": self.maxs.get(col),
                "date_format": self.date_formats.get(col),
            })
        sample = self.sample if self.sample is not None else pd.DataFrame()
        profile = {
            "n_rows": self.n_rows, "n_columns": len(self.columns), "columns": columns,
            "duplicate_rows": duplicates, "duplicate_method": "hash-based (approximate, chunked)",
            "sample": sample_records(sample, self.sample_rows, self.cell_width), "notes": notes,
        }
        if header_row_suspect(sample):
            profile["notes"].append("Most column names are 'Unnamed: N' - header may not be on row 1.")
        return profile


def profile_chunks(chunks: Iterable[pd.DataFrame], sample_rows: int = 5,
                   cell_width: int = 60) -> dict[str, Any]:
    profiler = ChunkProfiler(sample_rows, cell_width)
    for chunk in chunks:
        profiler.add(chunk)
    return profiler.result()
