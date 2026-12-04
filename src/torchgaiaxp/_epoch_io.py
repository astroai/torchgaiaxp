"""Load DR4 Archive epoch rows and per-source Avro records."""

from __future__ import annotations

import io
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ._epoch_model import CcdGate, EpochSpectrum, XpType, XpWindowClass
from ._payload import (
    DEFAULT_PAYLOAD_BYTES,
    check_size,
    gunzip_limited,
    read_limited,
    validate_payload_limit,
)
from .archive import DEFAULT_ARCHIVE_SERVER, GaiaArchiveClient, validate_source_ids
from .io import _parse_votable_cell_array, _read_votable_xml

_ARCHIVE_SUFFIXES = (".csv", ".ecsv", ".parquet", ".xml", ".vot", ".votable", ".fits", ".fit")
_MAX_COMPRESSION_DEPTH = 2
_EPOCH_SOURCE_CHUNK_SIZE = 128


class EpochSpectra(dict[int, list[EpochSpectrum]]):
    """Epoch spectra grouped by source, with the original transit row order."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._transit_keys = (
            list(args[0].transit_keys) if args and isinstance(args[0], EpochSpectra) else []
        )

    def __getitem__(self, source_id):
        return super().__getitem__(int(source_id) if isinstance(source_id, str) else source_id)

    def get(self, source_id, default=None):
        try:
            return self[source_id]
        except (KeyError, ValueError):
            return default

    def __contains__(self, source_id):
        try:
            key = int(source_id) if isinstance(source_id, str) else source_id
        except ValueError:
            return False
        return super().__contains__(key)

    @property
    def transit_keys(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._transit_keys)

    def get_transit(self, transit_id: int | str) -> tuple[int, list[EpochSpectrum]] | None:
        transit_id = int(transit_id)
        for source_id, spectra in self.items():
            matching = [epoch for epoch in spectra if epoch.transit_id == transit_id]
            if matching:
                return source_id, matching
        return next(
            (
                (source, [])
                for source, epoch in self._transit_keys
                if epoch == transit_id and source in self
            ),
            None,
        )

    def copy(self) -> EpochSpectra:
        return type(self)(self)

    def __repr__(self) -> str:
        keys = list(islice(self, 3))
        preview = f"{keys!r}" if len(self) <= 3 else f"{keys!r}"[:-1] + ", ...]"
        return f"EpochSpectra(n_sources={len(self)}, source_ids={preview})"


def _epoch_array(value, *, dtype=np.float64) -> np.ndarray | None:
    if value is None or value is pd.NA or value is np.ma.masked:
        return None
    if isinstance(value, str):
        if value.strip().lower() in ("", "null", "none", "nan", "--"):
            return None
        value = _parse_votable_cell_array(value)
    elif np.isscalar(value) and pd.isna(value):
        return None
    if np.ma.isMaskedArray(value) and value.mask.any():
        if value.mask.all():
            return None
        value = value.astype(np.float64).filled(np.nan)
    array = np.asarray(value)
    if array.dtype == object:
        missing = pd.isna(array)
        if missing.all():
            return None
        if dtype is np.int64:
            array = np.asarray(array[~missing], dtype=np.float64)
            array = array[np.isfinite(array)]
        else:
            array = np.where(missing, np.nan, array).astype(dtype)
    elif dtype is np.int64:
        array = array[np.isfinite(array)]
    return np.asarray(array, dtype=dtype) if array.size else None


def _parse_int(value, name: str) -> int:
    if value is None or value is pd.NA or value is np.ma.masked:
        raise ValueError(f"Missing required integer field {name!r}")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"Invalid integer field {name!r}: {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in ("", "null", "none", "nan", "--"):
            raise ValueError(f"Missing required integer field {name!r}")
        try:
            return int(stripped)
        except ValueError:
            parsed = float(stripped)
            if not np.isfinite(parsed) or not parsed.is_integer():
                raise ValueError(f"Invalid integer field {name!r}: {value!r}") from None
            return int(parsed)
    if np.isscalar(value) and pd.isna(value):
        raise ValueError(f"Missing required integer field {name!r}")
    if isinstance(value, (float, np.floating)):
        parsed = float(value)
        if not np.isfinite(parsed) or not parsed.is_integer():
            raise ValueError(f"Invalid integer field {name!r}: {value!r}")
        return int(parsed)
    return int(value)


def _parse_obs_ars(value) -> float:
    if value is None or value is pd.NA or value is np.ma.masked:
        return 30.0
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in ("", "null", "none", "nan", "--"):
            return 30.0
        value = stripped
    elif np.isscalar(value) and pd.isna(value):
        return 30.0
    parsed = float(value)
    return parsed if np.isfinite(parsed) else 30.0


def _records_for_row(row) -> list[EpochSpectrum]:
    records = []
    for xp in XpType:
        prefix = xp.name.lower()
        pwl = _epoch_array(row.get(f"{prefix}_pseudo_wavelength"))
        if pwl is None:
            continue
        flux = _epoch_array(row.get(f"{prefix}_flux"))
        error = _epoch_array(row.get(f"{prefix}_flux_error"))
        if flux is None or error is None:
            raise ValueError(
                f"Transit {row['transit_id']} has {prefix.upper()} positions without flux and errors"
            )
        records.append(
            EpochSpectrum(
                transit_id=_parse_int(row["transit_id"], "transit_id"),
                xp=xp,
                window_class=XpWindowClass(_parse_int(row["window_class"], "window_class")),
                gate=CcdGate(_parse_int(row[f"{prefix}_gate"], f"{prefix}_gate")),
                ac_win_centre=float(row[f"{prefix}_ac_window_centre"]),
                ac_ce=float(row[f"{prefix}_ac_ce"]),
                ac_rate=float(row[f"{prefix}_ac_rate"]),
                # The Archive normally omits this coordinate. The nominal ARS is 30.
                obs_ars=_parse_obs_ars(row.get(f"{prefix}_obs_ars", 30.0)),
                pwl=pwl,
                flux=flux,
                flux_error=error,
                masked_samples=_epoch_array(row.get(f"{prefix}_masked_samples"), dtype=np.int64),
            )
        )
    return records


def _normalize_columns(data: pd.DataFrame) -> pd.DataFrame:
    return data.rename(columns=str.lower).reset_index(drop=True)


def _astropy_frame(table) -> pd.DataFrame:
    return pd.DataFrame({name: list(table[name]) for name in table.colnames})


def _read_epoch_payload(
    raw: bytes, content_type: str = "", *, max_payload_bytes: int = DEFAULT_PAYLOAD_BYTES
) -> pd.DataFrame:
    limit = validate_payload_limit(max_payload_bytes)
    check_size(len(raw), limit, label="XP epoch payload")
    remaining = limit

    def decode(payload: bytes, ct: str, depth: int) -> pd.DataFrame:
        nonlocal remaining
        if payload.startswith((b"\x1f\x8b", b"PK")) and depth >= _MAX_COMPRESSION_DEPTH:
            raise ValueError(f"XP epoch payload exceeds compression depth {_MAX_COMPRESSION_DEPTH}")
        if payload.startswith(b"\x1f\x8b"):
            decoded = gunzip_limited(payload, remaining, label="XP epoch gzip output")
            remaining -= len(decoded)
            return decode(decoded, ct, depth + 1)
        if payload.startswith(b"PK"):
            frames = []
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                members = [member for member in archive.infolist() if not member.is_dir()]
                check_size(
                    sum(member.file_size for member in members),
                    remaining,
                    label="Declared XP epoch ZIP output",
                )
                for member in members:
                    lower = member.filename.lower().removesuffix(".gz")
                    if lower.endswith(("_metadata.csv", "_sampling.csv")):
                        continue
                    if lower.endswith(_ARCHIVE_SUFFIXES):
                        with archive.open(member) as stream:
                            member_bytes = read_limited(
                                stream, remaining, label="XP epoch ZIP output"
                            )
                        remaining -= len(member_bytes)
                        frames.append(decode(member_bytes, "", depth + 1))
            if not frames:
                raise ValueError("No supported epoch-spectrum table in ZIP archive")
            return pd.concat(frames, ignore_index=True)
        return _read_epoch_table(payload, ct)

    return decode(raw, content_type, 0)


def _read_epoch_table(raw: bytes, content_type: str) -> pd.DataFrame:
    if raw.startswith(b"PAR1"):
        return _normalize_columns(pq.read_table(io.BytesIO(raw)).to_pandas())
    if raw.startswith(b"SIMPLE  ="):
        try:
            import torchfits
        except ImportError:
            from astropy.table import Table

            return _normalize_columns(_astropy_frame(Table.read(io.BytesIO(raw), format="fits")))
        with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            tmp.write(raw)
            tmp.flush()
            return _normalize_columns(torchfits.table.read(tmp.name).to_pandas())
    if raw.lstrip().startswith(b"<") or "votable" in content_type.lower():
        names, _, rows, binary = _read_votable_xml(raw)
        if binary:
            from astropy.io.votable import parse_single_table

            table = parse_single_table(io.BytesIO(raw)).to_table(use_names_over_ids=True)
            return _normalize_columns(_astropy_frame(table))
        return pd.DataFrame(rows, columns=names)
    if raw.startswith(b"# %ECSV"):
        from astropy.table import Table

        return _normalize_columns(_astropy_frame(Table.read(io.BytesIO(raw), format="ascii.ecsv")))
    return _read_epoch_csv(io.BytesIO(raw))


def _read_epoch_csv(stream) -> pd.DataFrame:
    header = pd.read_csv(stream, comment="#", nrows=0).columns
    stream.seek(0)
    id_dtypes = {
        col: "Int64"
        for col in header
        if str(col).lower() in ("source_id", "transit_id", "solution_id")
    }
    return _normalize_columns(
        pd.read_csv(
            stream,
            comment="#",
            dtype=id_dtypes,
        )
    )


def _check_epoch_columns(data: pd.DataFrame) -> pd.DataFrame:
    columns = set(data)
    required = {"source_id", "transit_id"}
    if not required <= columns or not {"bp_pseudo_wavelength", "rp_pseudo_wavelength"} & columns:
        raise ValueError(
            "Expected an XP epoch table with source_id, transit_id and pseudo-wavelength columns"
        )
    return data


def _read_epoch_rows(
    input_data,
    *,
    username,
    password,
    credentials_file,
    archive_server,
    max_payload_bytes: int = DEFAULT_PAYLOAD_BYTES,
    chunk_size: int = _EPOCH_SOURCE_CHUNK_SIZE,
) -> pd.DataFrame:
    max_payload_bytes = validate_payload_limit(max_payload_bytes)
    if isinstance(input_data, pd.DataFrame):
        return _check_epoch_columns(_normalize_columns(input_data))
    if isinstance(input_data, pd.Series):
        return _check_epoch_columns(_normalize_columns(pd.DataFrame([input_data.to_dict()])))
    if isinstance(input_data, (bytes, bytearray, memoryview)):
        size = input_data.nbytes if isinstance(input_data, memoryview) else len(input_data)
        check_size(size, max_payload_bytes, label="XP epoch payload")
        return _check_epoch_columns(
            _read_epoch_payload(bytes(input_data), max_payload_bytes=max_payload_bytes)
        )
    query = isinstance(input_data, str) and input_data.strip().lower().startswith("select")
    if isinstance(input_data, (str, Path)) and not query:
        path = Path(input_data)
        if path.suffix.lower() == ".parquet":
            return _check_epoch_columns(_normalize_columns(pq.read_table(path).to_pandas()))
        with path.open("rb") as stream:
            prefix = stream.read(16).lstrip()
            stream.seek(0)
            if path.suffix.lower() == ".csv" and not prefix.startswith(
                (b"PK", b"\x1f\x8b", b"PAR1", b"SIMPLE  =", b"<", b"# %ECSV")
            ):
                return _check_epoch_columns(_read_epoch_csv(stream))
            raw = read_limited(stream, max_payload_bytes, label="XP epoch file")
        return _check_epoch_columns(_read_epoch_payload(raw, max_payload_bytes=max_payload_bytes))
    if isinstance(input_data, Mapping):
        raise TypeError("Use evaluate_aij for loaded epoch-spectrum mappings")
    if not query:
        selected = input_data if isinstance(input_data, Iterable) else [input_data]
        selected = validate_source_ids(selected)
    client = GaiaArchiveClient(
        archive_server=archive_server,
        username=username,
        password=password,
        credentials_file=credentials_file,
        max_response_bytes=max_payload_bytes,
    )
    if query:
        raw, content_type = client._query_payload(input_data, format="csv")
        table = _read_epoch_payload(raw, content_type, max_payload_bytes=max_payload_bytes)
        if "transit_id" in table:
            return _check_epoch_columns(table)
        if "source_id" not in table:
            raise ValueError("ADQL must return source_id or XP epoch spectra")
        selected = table["source_id"].tolist()
        if not selected:
            return pd.DataFrame(columns=["source_id", "transit_id"])
    frames = [
        _read_epoch_payload(raw, content_type, max_payload_bytes=max_payload_bytes)
        for raw, content_type in client._fetch_source_payloads(
            selected,
            release="dr4",
            retrieval_type="EPOCH_SPECTRUM_XP",
            data_structure="DATAMODEL_GAIA",
            format="csv",
            data_release=None,
            chunk_size=chunk_size,
        )
    ]
    return _check_epoch_columns(pd.concat(frames, ignore_index=True))


def _selected_sources(source_ids) -> set[int] | None:
    if source_ids is None:
        return None
    values = (
        list(source_ids)
        if isinstance(source_ids, Iterable) and not isinstance(source_ids, (str, bytes))
        else [source_ids]
    )
    return set(validate_source_ids(values)) if values else set()


def load_epoch_spectra(
    input_data,
    source_ids=None,
    username: str | None = None,
    password: str | None = None,
    credentials_file: str | Path | None = None,
    release: str = "dr4",
    *,
    remove_missing: bool = False,
    disable_info: bool = False,
    archive_server: str = DEFAULT_ARCHIVE_SERVER,
    max_payload_bytes: int = DEFAULT_PAYLOAD_BYTES,
    chunk_size: int = _EPOCH_SOURCE_CHUNK_SIZE,
) -> EpochSpectra:
    """Load DR4 XP transit spectra from a local table, Archive source IDs or ADQL.

    `max_payload_bytes` limits each download or buffered file and the cumulative
    expansion of its ZIP and gzip contents. Local uncompressed CSV, Parquet
    and Avro are read from disk. `chunk_size` controls the number of source IDs
    sent in each DataLink request.
    """
    del disable_info
    if str(release).lower() != "dr4":
        raise ValueError("XP epoch spectra are only available for DR4")
    if not isinstance(remove_missing, (bool, np.bool_)):
        raise TypeError("remove_missing must be a boolean")
    if isinstance(input_data, (str, Path)) and Path(input_data).suffix.lower() == ".avro":
        loaded = load_epoch_spectra_from_avro(input_data, source_ids=source_ids)
        if remove_missing:
            for source, epochs in tuple(loaded.items()):
                if not epochs:
                    del loaded[source]
        return loaded
    wanted = _selected_sources(source_ids)
    data = _read_epoch_rows(
        input_data,
        username=username,
        password=password,
        credentials_file=credentials_file,
        archive_server=archive_server,
        max_payload_bytes=max_payload_bytes,
        chunk_size=chunk_size,
    )
    output = EpochSpectra()
    for row in data.to_dict("records"):
        source = _parse_int(row["source_id"], "source_id")
        if wanted is not None and source not in wanted:
            continue
        epochs = _records_for_row(row)
        if epochs or not remove_missing:
            output.setdefault(source, []).extend(epochs)
            output._transit_keys.append((source, _parse_int(row["transit_id"], "transit_id")))
    return output


def load_epoch_spectra_from_avro(path: str | Path, source_ids=None) -> EpochSpectra:
    """Read grouped, per-source DR4 epoch spectra in SourceCcdSpectra Avro format."""
    from fastavro import reader

    wanted = _selected_sources(source_ids)
    windows = {"OneD": XpWindowClass.ONE_D, "TwoD": XpWindowClass.TWO_D}
    gates = {
        "None": CcdGate.NONE,
        "Gate05": CcdGate.GATE05,
        "Gate07": CcdGate.GATE07,
        "Gate09": CcdGate.GATE09,
        "Gate11": CcdGate.GATE11,
    }
    output = EpochSpectra()
    seen = set()
    with Path(path).open("rb") as stream:
        for record in reader(stream):
            source = int(record["sourceId"])
            if wanted is not None and source not in wanted:
                continue
            masks = {
                int(mask["transitId"]): mask["maskedSamples"]
                for mask in record.get("masks") or ()
                if mask is not None
            }
            xp = XpType[record["type"]]
            spectra = output.setdefault(source, [])
            for transit in record.get("spec") or ():
                if transit is None:
                    continue
                transit_id = int(transit["transitId"])
                key = source, transit_id
                if key not in seen:
                    output._transit_keys.append(key)
                    seen.add(key)
                spectra.append(
                    EpochSpectrum(
                        transit_id=transit_id,
                        xp=xp,
                        window_class=windows[transit["wc"]],
                        gate=gates[transit["acq"]["gate"]["gate"]],
                        ac_win_centre=float(transit["acq"]["window"]["acWinCen"]),
                        ac_ce=float(transit["acCentringError"]),
                        ac_rate=float(transit["acRate"]),
                        obs_ars=float(transit["obsArs"]["value"]),
                        pwl=np.asarray(transit["refPos"]["values"], dtype=float),
                        flux=np.asarray(transit["values"], dtype=float),
                        flux_error=np.asarray(transit["errors"], dtype=float),
                        masked_samples=masks.get(transit_id),
                    )
                )
    return output
