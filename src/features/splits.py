"""Time-based train / validation / test split with explicit leakage checks.

The split key is a *time*, not a row: every row that shares a timestamp (all roads on one date; all readings of one
collection cycle) lands in the same split, and the three splits are strictly ordered in time:

    train:  key <= train_end
    val:    train_end + gap  <  key <= val_end
    test:   key > val_end + gap
    (rows that fall inside a gap are "purged": in no split)

``gap`` is the purge window. With one-step-ahead targets and features that only look backwards it can be zero; raise it
when features or targets span a horizon, so no training row's window overlaps a later split.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd


class SplitLeakageError(AssertionError):
    """A split violates the time ordering (a model trained on it could see the future)."""


@dataclass(frozen=True)
class Cutoffs:
    train_end: pd.Timestamp
    val_end: pd.Timestamp
    gap: pd.Timedelta = pd.Timedelta(0)

    def to_json(self) -> dict:
        return {"train_end": self.train_end.isoformat(), "val_end": self.val_end.isoformat(), "gap_seconds": self.gap.total_seconds()}

    @staticmethod
    def from_json(d: dict) -> "Cutoffs":
        return Cutoffs(pd.Timestamp(d["train_end"]), pd.Timestamp(d["val_end"]), pd.Timedelta(seconds=float(d.get("gap_seconds", 0))))


def compute_cutoffs(times: pd.Series, train_frac: float = 0.70, val_frac: float = 0.15, gap: pd.Timedelta = pd.Timedelta(0)) -> Cutoffs:
    """Cut the sorted *unique* timestamps into train/val/test by fraction of distinct time points."""
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("fractions must be positive and leave room for a test set")
    u = pd.Series(pd.to_datetime(times).dropna().unique()).sort_values().reset_index(drop=True)
    if len(u) < 3:
        raise ValueError(f"need at least 3 distinct timestamps to split, got {len(u)}")
    i_train = max(0, math.ceil(len(u) * train_frac) - 1)
    i_val = min(len(u) - 2, max(i_train + 1, math.ceil(len(u) * (train_frac + val_frac)) - 1))
    return Cutoffs(pd.Timestamp(u[i_train]), pd.Timestamp(u[i_val]), gap)


def assign_split(times: pd.Series, cut: Cutoffs) -> pd.Series:
    """Label each timestamp 'train' / 'val' / 'test' / 'purged'."""
    t = pd.to_datetime(times)
    if t.dt.tz is not None and cut.train_end.tzinfo is None:
        cut = Cutoffs(cut.train_end.tz_localize(t.dt.tz), cut.val_end.tz_localize(t.dt.tz), cut.gap)
    label = pd.Series("purged", index=times.index, dtype=object)
    label[t <= cut.train_end] = "train"
    label[(t > cut.train_end + cut.gap) & (t <= cut.val_end)] = "val"
    label[t > cut.val_end + cut.gap] = "test"
    return label


def check_no_leakage(parts: dict[str, pd.DataFrame], time_col: str, gap: pd.Timedelta = pd.Timedelta(0)) -> dict:
    """Raise SplitLeakageError unless train < val < test strictly in time with no shared timestamps; returns a summary.

    Disjoint timestamps already imply disjoint rows (a row has exactly one timestamp), so no row can be in two splits.
    """
    names = ["train", "val", "test"]
    for n in names:
        if n not in parts:
            raise SplitLeakageError(f"missing split '{n}'")
        if parts[n].empty:
            raise SplitLeakageError(f"split '{n}' is empty")
    t = {n: pd.to_datetime(parts[n][time_col]) for n in names}
    for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
        if t[a].max() >= t[b].min():
            raise SplitLeakageError(f"'{a}' ends ({t[a].max()}) at or after '{b}' starts ({t[b].min()})")
        if set(t[a]) & set(t[b]):
            raise SplitLeakageError(f"'{a}' and '{b}' share timestamps")
    for a, b in (("train", "val"), ("val", "test")):
        if t[b].min() - t[a].max() < gap:
            raise SplitLeakageError(f"purge gap violated between '{a}' and '{b}'")
    return {n: {"rows": len(parts[n]), "start": t[n].min().isoformat(), "end": t[n].max().isoformat(), "distinct_times": int(t[n].nunique())} for n in names}


def split_frame(df: pd.DataFrame, time_col: str, cut: Cutoffs) -> dict[str, pd.DataFrame]:
    label = assign_split(df[time_col], cut)
    return {n: df[label == n].copy() for n in ("train", "val", "test")}

