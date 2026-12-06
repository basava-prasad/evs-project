"""Block-level reader for OSM PBF files (native, parallel, no per-entity Python objects).

An OSM PBF is a sequence of independent blobs: ``[4-byte big-endian header length]
[BlobHeader][Blob]``. Each data blob holds one PrimitiveBlock (~8,000 entities).
This module walks the protobuf wire format directly and computes, per block:

* entity counts (nodes / ways / relations) - dense-node ids are counted as the
  number of varint terminators in the packed ``id`` field (one numpy comparison);
* for ways: the ``highway`` value, the tag keys of highway ways, node-reference
  statistics, version and timestamp range - by decoding only the small packed
  ``keys`` / ``vals`` integer lists against the block's string table;
* for relations: the ``type`` tag (and ``route=road``).

Why not pyosmium for this? Measured on this machine, every Python-visible
libosmium object costs 50-200 microseconds (iterating the tags of one way took
~200 us; a ``SimpleHandler.node`` pass ran at ~23,000 nodes/s), so one pass over
the ~290 million nodes of the India extract would take hours. Blocks are
independent, so this reader also parallelises across processes, and only one
decompressed blob (<= 32 MiB by the PBF specification, typically < 1 MiB) is
in memory per worker at a time.

Unsupported blob compression raises ``UnsupportedBlob``; malformed data raises
``PbfFormatError``. Results are cross-checked against libosmium in the tests.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

MAX_HEADER_BYTES = 64 * 1024        # PBF spec limit for BlobHeader
MAX_BLOB_BYTES = 32 * 1024 * 1024   # PBF spec limit for a Blob


class PbfFormatError(ValueError):
    """The file is not a well-formed OSM PBF."""


class UnsupportedBlob(PbfFormatError):
    """Blob uses a compression this reader does not implement."""


@dataclass(frozen=True)
class BlobRef:
    offset: int       # byte offset of the 4-byte length prefix
    end: int          # byte offset of the next blob
    kind: str         # 'OSMHeader' or 'OSMData'


def _varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        try:
            b = buf[pos]
        except IndexError as exc:
            raise PbfFormatError("truncated varint") from exc
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7
        if shift > 63:
            raise PbfFormatError("varint too long")


def _fields(buf: bytes | memoryview) -> Iterator[tuple[int, int, int | bytes | memoryview]]:
    """Yield (field_number, wire_type, value) for a protobuf message; length-delimited values are views."""
    pos, n = 0, len(buf)
    view = memoryview(buf)
    while pos < n:
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 2:
            length, pos = _varint(buf, pos)
            if pos + length > n:
                raise PbfFormatError("length-delimited field overruns its message")
            val, pos = view[pos:pos + length], pos + length
        elif wire == 1:
            val, pos = int.from_bytes(buf[pos:pos + 8], "little"), pos + 8
        elif wire == 5:
            val, pos = int.from_bytes(buf[pos:pos + 4], "little"), pos + 4
        else:
            raise PbfFormatError(f"unsupported protobuf wire type {wire}")
        yield field, wire, val


def iter_blobs(path: Path) -> Iterator[BlobRef]:
    """Walk the blob headers of the whole file by seeking (reads ~100 bytes per blob)."""
    size = Path(path).stat().st_size
    with open(path, "rb") as fh:
        pos = 0
        while pos < size:
            fh.seek(pos)
            prefix = fh.read(4)
            if len(prefix) < 4:
                raise PbfFormatError(f"truncated blob length prefix at byte {pos}")
            (hlen,) = struct.unpack(">I", prefix)
            if not 0 < hlen <= MAX_HEADER_BYTES:
                raise PbfFormatError(f"implausible BlobHeader size {hlen} at byte {pos} - not an OSM PBF?")
            header = fh.read(hlen)
            if len(header) < hlen:
                raise PbfFormatError(f"truncated BlobHeader at byte {pos}")
            kind, datasize = "", -1
            for field, _, val in _fields(header):
                if field == 1:
                    kind = bytes(val).decode("ascii", "replace")
                elif field == 3:
                    datasize = int(val)
            if datasize < 0 or datasize > MAX_BLOB_BYTES:
                raise PbfFormatError(f"implausible Blob size {datasize} at byte {pos}")
            end = pos + 4 + hlen + datasize
            if end > size:
                raise PbfFormatError(f"file truncated: blob at byte {pos} extends past end of file")
            yield BlobRef(pos, end, kind)
            pos = end


def read_blob_payload(fh, ref: BlobRef) -> bytes:
    """Return the decompressed payload of a blob."""
    fh.seek(ref.offset)
    (hlen,) = struct.unpack(">I", fh.read(4))
    fh.seek(ref.offset + 4 + hlen)
    blob = fh.read(ref.end - (ref.offset + 4 + hlen))
    raw = zdata = None
    other = False
    for field, _, val in _fields(blob):
        if field == 1:
            raw = bytes(val)
        elif field == 3:
            zdata = val
        elif field in (4, 6, 7):
            other = True
    if raw is not None:
        return raw
    if zdata is not None:
        try:
            return zlib.decompress(zdata)
        except zlib.error as exc:
            raise PbfFormatError(f"corrupt zlib data in blob at byte {ref.offset}: {exc}") from exc
    raise UnsupportedBlob("blob uses a compression other than zlib/raw" if other else "blob has no data")


def _packed(view) -> list[int]:
    """Decode a packed (unsigned) varint field."""
    raw = bytes(view)
    if not raw:
        return []
    if max(raw) < 0x80:                      # fast path: every value fits in one byte
        return list(raw)
    out, pos, n = [], 0, len(raw)
    while pos < n:
        b = raw[pos]
        pos += 1
        if b < 0x80:
            out.append(b)
            continue
        val, shift = b & 0x7F, 7
        while True:
            b = raw[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if b < 0x80:
                break
            shift += 7
        out.append(val)
    return out


def _zigzag_sum_tail(view) -> int:
    """Sum of the zigzag-decoded deltas of a packed sint64 field, excluding the first value."""
    raw = bytes(view)
    pos, n, first, total = 0, len(raw), True, 0
    while pos < n:
        val, shift = 0, 0
        while True:
            b = raw[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if b < 0x80:
                break
            shift += 7
        if first:
            first = False
        else:
            total += (val >> 1) ^ -(val & 1)
    return total


def _count_terminators(view) -> int:
    return int(np.count_nonzero(np.frombuffer(view, dtype=np.uint8) < 0x80))


class BlockStats:
    """Mergeable accumulator (plain Python types, picklable)."""

    __slots__ = ("nodes", "ways", "relations", "data_blobs", "bytes", "hw_ways", "hw_values", "hw_keys",
                 "refs_total", "refs_min", "refs_max", "refs_lt2", "closed", "with_version", "ts_min", "ts_max",
                 "id_min", "id_max", "rel_types", "road_routes")

    def __init__(self) -> None:
        self.nodes = self.ways = self.relations = self.data_blobs = self.bytes = 0
        self.hw_ways = self.refs_total = self.refs_max = self.refs_lt2 = self.closed = self.with_version = 0
        self.refs_min = self.ts_min = self.ts_max = self.id_min = self.id_max = None
        self.hw_values: dict[str, int] = {}
        self.hw_keys: dict[str, int] = {}
        self.rel_types: dict[str, int] = {}
        self.road_routes = 0

    def merge_dict(self, o: dict) -> None:
        for k in ("nodes", "ways", "relations", "data_blobs", "bytes", "hw_ways", "refs_total", "refs_lt2",
                  "closed", "with_version", "road_routes"):
            setattr(self, k, getattr(self, k) + o[k])
        self.refs_max = max(self.refs_max, o["refs_max"])
        for k, fn in (("refs_min", min), ("ts_min", min), ("ts_max", max), ("id_min", min), ("id_max", max)):
            a, b = getattr(self, k), o[k]
            setattr(self, k, b if a is None else a if b is None else fn(a, b))
        for name in ("hw_values", "hw_keys", "rel_types"):
            mine = getattr(self, name)
            for key, n in o[name].items():
                mine[key] = mine.get(key, 0) + n

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}


def _string_table(view) -> list[bytes]:
    return [bytes(v) for f, w, v in _fields(view) if f == 1 and w == 2]


def _text(b: bytes) -> str:
    return b.decode("utf-8", "replace")


def _scan_ways(ways: list, strings: list[bytes], date_gran: int, st: BlockStats) -> None:
    try:
        hw = strings.index(b"highway")
    except ValueError:
        return                                   # no way of this block can carry a highway tag
    hv: dict[int, int] = {}
    hk: dict[int, int] = {}
    for buf in ways:
        pos, n = 0, len(buf)
        wid, keys, vals, info, refs = 0, None, None, None, None
        while pos < n:
            key = buf[pos]
            pos += 1
            if key >= 0x80:
                key, pos = _varint(buf, pos - 1)
            f, wire = key >> 3, key & 7
            if wire == 2:
                length = buf[pos]
                pos += 1
                if length >= 0x80:
                    length, pos = _varint(buf, pos - 1)
                v = buf[pos:pos + length]
                pos += length
                if f == 2:
                    keys = v
                    if hw not in _packed(v):     # keys precede vals: stop early for non-highway ways
                        keys = None
                        break
                elif f == 3:
                    vals = v
                elif f == 4:
                    info = v
                elif f == 8:
                    refs = v
            elif wire == 0:
                v, pos = _varint(buf, pos)
                if f == 1:
                    wid = v
            elif wire == 1:
                pos += 8
            elif wire == 5:
                pos += 4
            else:
                raise PbfFormatError(f"unsupported wire type {wire} in a way")
        if keys is None or vals is None:
            continue
        klist = _packed(keys)
        vlist = _packed(vals)
        st.hw_ways += 1
        value_idx = vlist[klist.index(hw)]
        hv[value_idx] = hv.get(value_idx, 0) + 1
        for k in klist:
            hk[k] = hk.get(k, 0) + 1
        st.id_min = wid if st.id_min is None else min(st.id_min, wid)
        st.id_max = wid if st.id_max is None else max(st.id_max, wid)
        nrefs = _count_terminators(refs) if refs else 0
        st.refs_total += nrefs
        st.refs_max = max(st.refs_max, nrefs)
        st.refs_min = nrefs if st.refs_min is None else min(st.refs_min, nrefs)
        if nrefs < 2:
            st.refs_lt2 += 1
        elif _zigzag_sum_tail(refs) == 0:
            st.closed += 1
        if info is not None:
            for f, w, v in _fields(info):
                if f == 1 and v:                      # version
                    st.with_version += 1
                elif f == 2 and v:                    # timestamp, in units of date_granularity milliseconds
                    secs = v * date_gran // 1000
                    st.ts_min = secs if st.ts_min is None else min(st.ts_min, secs)
                    st.ts_max = secs if st.ts_max is None else max(st.ts_max, secs)
    for idx, c in hv.items():
        name = _text(strings[idx])
        st.hw_values[name] = st.hw_values.get(name, 0) + c
    for idx, c in hk.items():
        name = _text(strings[idx])
        st.hw_keys[name] = st.hw_keys.get(name, 0) + c


def _scan_relations(rels: list, strings: list[bytes], st: BlockStats) -> None:
    type_idx = strings.index(b"type") if b"type" in strings else -1
    route_idx = strings.index(b"route") if b"route" in strings else -1
    road_val = strings.index(b"road") if b"road" in strings else -1
    for buf in rels:
        keys = vals = None
        pos, n = 0, len(buf)
        while pos < n:
            key, pos = _varint(buf, pos)
            f, wire = key >> 3, key & 7
            if wire == 2:
                length, pos = _varint(buf, pos)
                v = buf[pos:pos + length]
                pos += length
                if f == 2:
                    keys = v
                elif f == 3:
                    vals = v
                    break
            elif wire == 0:
                _, pos = _varint(buf, pos)
            elif wire == 1:
                pos += 8
            elif wire == 5:
                pos += 4
            else:
                raise PbfFormatError(f"unsupported wire type {wire} in a relation")
        name = "(no type tag)"
        if keys is not None and vals is not None:
            klist, vlist = _packed(keys), _packed(vals)
            if type_idx in klist:
                name = _text(strings[vlist[klist.index(type_idx)]])
            if route_idx in klist and road_val >= 0 and vlist[klist.index(route_idx)] == road_val:
                st.road_routes += 1
        st.rel_types[name] = st.rel_types.get(name, 0) + 1


def _split_group(group, nodes_dense: list, ways: list, rels: list) -> int:
    """Split a PrimitiveGroup into its entity messages. Returns the number of non-dense nodes."""
    pos, n, plain_nodes = 0, len(group), 0
    while pos < n:
        key = group[pos]
        pos += 1
        if key >= 0x80:
            key, pos = _varint(group, pos - 1)
        f, wire = key >> 3, key & 7
        if wire != 2:
            if wire == 0:
                _, pos = _varint(group, pos)
            elif wire == 1:
                pos += 8
            elif wire == 5:
                pos += 4
            else:
                raise PbfFormatError(f"unsupported wire type {wire} in a primitive group")
            continue
        length = group[pos]
        pos += 1
        if length >= 0x80:
            length, pos = _varint(group, pos - 1)
        if pos + length > n:
            raise PbfFormatError("entity overruns its primitive group")
        if f == 3:
            ways.append(group[pos:pos + length])
        elif f == 4:
            rels.append(group[pos:pos + length])
        elif f == 2:
            nodes_dense.append(group[pos:pos + length])
        elif f == 1:
            plain_nodes += 1
        pos += length
    return plain_nodes


def scan_block(payload: bytes, st: BlockStats) -> None:
    """Accumulate one decompressed PrimitiveBlock into ``st``."""
    st_view, groups, date_gran = None, [], 1000
    for field, wire, val in _fields(payload):
        if field == 1 and wire == 2:
            st_view = val
        elif field == 2 and wire == 2:
            groups.append(val)
        elif field == 18 and wire == 0:
            date_gran = int(val) or 1000
    strings: list[bytes] | None = None
    for group in groups:
        ways, rels, dense = [], [], []
        st.nodes += _split_group(group, dense, ways, rels)
        for dn in dense:                         # DenseNodes: id = packed sint64, one id per terminating byte
            for dfield, dwire, ids in _fields(dn):
                if dfield == 1 and dwire == 2:
                    st.nodes += _count_terminators(ids)
        st.ways += len(ways)
        st.relations += len(rels)
        if (ways or rels) and strings is None:
            strings = _string_table(st_view) if st_view is not None else []
        if ways:
            _scan_ways(ways, strings, date_gran, st)
        if rels:
            _scan_relations(rels, strings, st)


def scan_range(path: str, refs: list[tuple[int, int, str]]) -> dict:
    """Worker entry point: scan a list of ``(offset, end, kind)`` blobs. Returns a picklable dict."""
    st = BlockStats()
    with open(path, "rb") as fh:
        for offset, end, kind in refs:
            st.bytes += end - offset
            if kind != "OSMData":
                continue
            scan_block(read_blob_payload(fh, BlobRef(offset, end, kind)), st)
            st.data_blobs += 1
    return st.to_dict()


def parse_header(path: Path) -> dict:
    """Decode the OSMHeader blob natively (bounding box and header options)."""
    first = next(iter_blobs(path), None)
    if first is None or first.kind != "OSMHeader":
        raise PbfFormatError("first blob is not an OSMHeader")
    with open(path, "rb") as fh:
        payload = read_blob_payload(fh, first)
    out: dict = {"required_features": [], "optional_features": []}
    for field, wire, val in _fields(payload):
        if field == 1 and wire == 2:             # HeaderBBox, sint64 nanodegrees
            box = {bf: ((bv >> 1) ^ -(bv & 1)) * 1e-9 for bf, _, bv in _fields(val)}
            if len(box) == 4:                    # left, right, top, bottom -> (minlon, minlat, maxlon, maxlat)
                out["bounds_wgs84"] = (box[1], box[4], box[2], box[3])
        elif field == 4 and wire == 2:
            out["required_features"].append(_text(bytes(val)))
        elif field == 5 and wire == 2:
            out["optional_features"].append(_text(bytes(val)))
        elif field == 16 and wire == 2:
            out["generator"] = _text(bytes(val))
        elif field == 17 and wire == 2:
            out["source"] = _text(bytes(val))
        elif field == 32 and wire == 0:
            out["replication_timestamp"] = int(val)
        elif field == 33 and wire == 0:
            out["replication_sequence_number"] = int(val)
        elif field == 34 and wire == 2:
            out["replication_base_url"] = _text(bytes(val))
    return out
