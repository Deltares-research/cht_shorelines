from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

from .io import (
    NumericTableLike,
    PathLike,
    RecordDataLike,
    ShorelinesModelProtocol,
    coerce_numeric_table,
    dataframe_from_records,
    maybe_path,
    normalize_file_name,
    normalize_probabilities,
    parse_compact_datetime,
    read_numeric_table,
    yyyymmddhhmm,
)


class BoundaryPoint(TypedDict):
    file_name: str
    x: float
    y: float
    hs_factor: float
    dir_offset: float


class ShorelinesWaveBoundaryConditions:
    def __init__(self, model: ShorelinesModelProtocol | None = None) -> None:
        self.model = model
        self.wave_climate = None
        self.wave_climate_file = None
        self.wave_timeseries = {}
        self.station_climates: dict[str, pd.DataFrame] = {}
        self.spatial_wave_file = None
        self.spatial_wave_points = []
        self.water_levels = None
        self.water_level_file = None
        self.water_level_series = {}
        self.water_level_list_file = None
        self.water_level_points = []
        self.wind = None
        self.wind_file = None
        self.wind_series = {}
        self.wind_list_file = None
        self.wind_points = []

    @property
    def root(self) -> Path:
        """
        Return the case root directory.

        Returns
        -------
        pathlib.Path
            Directory used to resolve and write boundary-condition files.
        """
        if self.model is not None:
            return Path(self.model.path)
        return Path.cwd()

    def set_wave_climate(
        self,
        data: RecordDataLike,
        file_name: PathLike = "waves.wvc",
    ) -> None:
        """Set a wave climate table with columns hs, tp, dir, and optional prob."""
        self.wave_climate = dataframe_from_records(data, ["hs", "tp", "dir"])
        self.station_climates.clear()
        self.wave_climate_file = normalize_file_name(file_name)
        self.wave_timeseries = {}
        self.spatial_wave_points = []
        self.spatial_wave_file = None
        if self.model is not None:
            self.model.input.variables.wvcfile = self.wave_climate_file

    def set_timeseries(
        self,
        data: RecordDataLike,
        file_name: PathLike = "waves.wvt",
    ) -> None:
        """Set a single wave time series with columns time, hs, tp, dir."""
        normalized_file_name = normalize_file_name(file_name)
        self.station_climates.clear()
        self.wave_timeseries = {
            normalized_file_name: dataframe_from_records(data, ["time", "hs", "tp", "dir"])
        }
        self.wave_climate = None
        self.wave_climate_file = normalized_file_name
        self.spatial_wave_points = []
        self.spatial_wave_file = None
        if self.model is not None:
            self.model.input.variables.wvcfile = normalized_file_name

    def add_timeseries_point(
        self,
        data: RecordDataLike,
        x: float,
        y: float,
        file_name: PathLike,
        hs_factor: float = 1.0,
        dir_offset: float = 0.0,
    ) -> None:
        """Add one spatially varying wave time-series point."""
        normalized_file_name = normalize_file_name(file_name)
        self.wave_timeseries[normalized_file_name] = dataframe_from_records(
            data, ["time", "hs", "tp", "dir"]
        )
        self.spatial_wave_points.append(
            {
                "file_name": normalized_file_name,
                "x": float(x),
                "y": float(y),
                "hs_factor": float(hs_factor),
                "dir_offset": float(dir_offset),
            }
        )

    def set_spatial_timeseries(
        self,
        points: Sequence[Mapping[str, object]],
        list_file: PathLike = "waves.wvt",
    ) -> None:
        """Set multiple wave time-series points.

        Each point is a mapping with ``data``, ``x``, ``y``, and ``file_name``.
        Optional keys are ``hs_factor`` and ``dir_offset``.
        """
        self.wave_climate = None
        self.wave_timeseries = {}
        self.station_climates.clear()
        self.spatial_wave_points = []
        for point in points:
            self.add_timeseries_point(
                point["data"],
                point["x"],
                point["y"],
                point["file_name"],
                point.get("hs_factor", 1.0),
                point.get("dir_offset", 0.0),
            )
        self.spatial_wave_file = normalize_file_name(list_file)
        if self.model is not None:
            self.model.input.variables.wvcfile = self.spatial_wave_file

    def import_spatial_climate(self, index_file: PathLike) -> None:
        """Load a station index and its climate tables for writing inside a new case.

        Paths in the index are relative to the index directory. Destination
        files use basenames so the new case never depends on the source tree.
        """
        self._import_spatial_wave_data(index_file, timeseries=False)

    def import_spatial_timeseries(self, index_file: PathLike) -> None:
        """Load a station index and its wave time series into the case."""
        self._import_spatial_wave_data(index_file, timeseries=True)

    def _import_spatial_wave_data(self, index_file: PathLike, *, timeseries: bool) -> None:
        path = Path(index_file)
        points = _read_point_list(path, strict=True)
        if not points:
            raise ValueError(f"{path}: expected at least one wave station")
        tables = {}
        sources = {path.name.casefold(): path.resolve()}
        for point in points:
            source = path.parent / point["file_name"].replace("\\", "/")
            destination = source.name.casefold()
            if destination == path.name.casefold():
                raise ValueError(f"{path}: duplicate destination filename {source.name}")
            if destination in sources:
                if sources[destination] != source.resolve():
                    raise ValueError(f"{path}: duplicate destination filename {source.name}")
                point["file_name"] = next(name for name in tables if name.casefold() == destination)
                continue
            data = read_numeric_table(source)
            if timeseries:
                if not len(data) or data.shape[1] != 4 or not _is_time_series(data, source):
                    raise ValueError(f"{source}: expected time series columns time, Hs, Tp, Dir")
                tables[source.name] = _wave_timeseries_dataframe(data)
            else:
                if not len(data) or data.shape[1] not in (3, 4) or _is_time_series(data, source):
                    raise ValueError(f"{source}: expected climate columns Hs, Tp, Dir[, Prob]")
                tables[source.name] = _wave_climate_dataframe(data)
            point["file_name"] = source.name
            sources[destination] = source.resolve()

        self.wave_timeseries = tables if timeseries else {}
        self.wave_climate = self.wave_climate_file = None
        self.station_climates = {} if timeseries else tables
        self.spatial_wave_points = points
        self.spatial_wave_file = path.name
        if self.model is not None:
            self.model.input.variables.wvcfile = path.name
            self.model.input.variables.waveclimfile = ""

    def set_water_levels(
        self,
        data: RecordDataLike,
        file_name: PathLike = "waterlevels.wat",
    ) -> None:
        """Set water-level data with columns time and swl."""
        self.water_levels = dataframe_from_records(data, ["time", "swl"])
        self.water_level_file = normalize_file_name(file_name)
        self.water_level_series = {}
        self.water_level_points = []
        self.water_level_list_file = None
        if self.model is not None:
            self.model.input.variables.watfile = self.water_level_file

    def set_wind(
        self,
        data: RecordDataLike,
        file_name: PathLike = "wind.wnd",
    ) -> None:
        """Set wind data with columns time, uz, and dir."""
        self.wind = dataframe_from_records(data, ["time", "uz", "dir"])
        self.wind_file = normalize_file_name(file_name)
        self.wind_series = {}
        self.wind_points = []
        self.wind_list_file = None
        if self.model is not None:
            self.model.input.variables.wndfile = self.wind_file

    def read(self) -> None:
        """
        Read wave, water-level, and wind boundary inputs from the model.
        """
        variables = getattr(self.model.input, "variables", None) if self.model else None
        if variables is None:
            return

        self._read_wave_source(
            getattr(variables, "wvcfile", "") or getattr(variables, "waveclimfile", "")
        )
        self._read_water_level_source(getattr(variables, "watfile", ""))
        self._read_wind_source(getattr(variables, "wndfile", ""))

    def write_wave_files(self) -> None:
        """Write the active offshore wave tables and their station index.

        Notes
        -----
        Write copies of external spatial wave inputs inside the case.
        For an attached model, update its offshore wave index reference.
        """
        if self.wave_timeseries and (self.wave_climate is not None or self.station_climates):
            raise ValueError("Wave input cannot mix climate and time series tables.")

        if self.spatial_wave_points:
            self._write_spatial_waves()
            return
        if self.wave_climate is not None:
            self._write_wave_climate(
                self.root / (self.wave_climate_file or "waves.wvc")
            )

        for file_name, data in self.wave_timeseries.items():
            self._write_wave_timeseries(self.root / file_name, data)
        for file_name, data in self.station_climates.items():
            self._write_wave_climate_data(self.root / file_name, data)

    def _write_spatial_waves(self) -> None:
        root = self.root.resolve()
        list_file = self.spatial_wave_file or self.wave_climate_file or "waves.wvt"
        stations = self.station_climates or self.wave_timeseries
        paths = {name: Path(name) for name in (list_file, *stations)}
        local = {name: (root / path).resolve() for name, path in paths.items()
                 if not path.is_absolute() and ".." not in path.parts}
        local = {name: path for name, path in local.items() if path.is_relative_to(root)}
        reserved = set(local.values())
        destinations = {}
        for name, source in paths.items():
            path = local.get(name)
            if path is None:
                # Localize outside inputs without overwriting original or unrelated files.
                path = root / source.name
                number = 1
                while path in reserved or path.exists() or path.is_symlink():
                    path = root / f"{source.stem}_{number}{source.suffix}"
                    number += 1
            reserved.add(path)
            destinations[name] = path.relative_to(root).as_posix()

        list_name = destinations[list_file]
        if any(point["file_name"] not in stations for point in self.spatial_wave_points):
            raise ValueError("Assign a wave file to every point before saving.")
        points = [dict(point, file_name=destinations[point["file_name"]])
                  for point in self.spatial_wave_points]
        tables = {destinations[name]: data for name, data in stations.items()}
        if list_name in tables or len(tables) != len(stations):
            raise ValueError("Wave station tables and the station index must use distinct paths.")
        write_table = self._write_wave_climate_data if self.station_climates else self._write_wave_timeseries
        for name, data in tables.items():
            write_table(root / name, data)
        self._write_spatial_point_list(root / list_name, points)
        self.spatial_wave_file = list_name
        self.spatial_wave_points = points
        if self.station_climates:
            self.station_climates = tables
        else:
            self.wave_timeseries = tables
        if self.model is not None:
            self.model.input.variables.wvcfile = list_name

    def write(self) -> None:
        """Write configured wave, water-level, and wind boundary files."""
        self.write_wave_files()

        if self.water_levels is not None:
            self._write_water_levels(
                self.root / (self.water_level_file or "waterlevels.wat")
            )

        for file_name, data in self.water_level_series.items():
            self._write_water_levels(self.root / file_name, data)

        if self.water_level_points:
            list_file = self.water_level_list_file or self.water_level_file or "waterlevels.wat"
            self._write_spatial_point_list(self.root / list_file, self.water_level_points)
            if self.model is not None:
                self.model.input.variables.watfile = list_file

        if self.wind is not None:
            self._write_wind(self.root / (self.wind_file or "wind.wnd"))

        for file_name, data in self.wind_series.items():
            self._write_wind(self.root / file_name, data)

        if self.wind_points:
            list_file = self.wind_list_file or self.wind_file or "wind.wnd"
            self._write_spatial_point_list(self.root / list_file, self.wind_points)
            if self.model is not None:
                self.model.input.variables.wndfile = list_file

    def check_times(self) -> tuple[bool, list[str]]:
        """
        Check whether time-series forcing covers the simulation period.

        Returns
        -------
        tuple of bool and list of str
            Boolean success flag and coverage messages for incomplete inputs.
        """
        messages = []
        variables = self.model.input.variables if self.model is not None else None
        if variables is None:
            return True, messages
        start = pd.Timestamp(variables.reftime)
        end = pd.Timestamp(variables.endofsimulation)

        for label, data in self.wave_timeseries.items():
            ok, msg = _covers(data, start, end, label)
            if not ok:
                messages.append(msg)
        for label, data in self.water_level_series.items():
            ok, msg = _covers(data, start, end, label)
            if not ok:
                messages.append(msg)
        for label, data in self.wind_series.items():
            ok, msg = _covers(data, start, end, label)
            if not ok:
                messages.append(msg)
        if self.water_levels is not None:
            ok, msg = _covers(self.water_levels, start, end, self.water_level_file)
            if not ok:
                messages.append(msg)
        if self.wind is not None:
            ok, msg = _covers(self.wind, start, end, self.wind_file)
            if not ok:
                messages.append(msg)
        return len(messages) == 0, messages

    def clear_wave_data(self) -> None:
        """Clear loaded offshore wave tables and their station index."""
        self.station_climates.clear()
        self.wave_climate = None
        self.wave_climate_file = None
        self.wave_timeseries = {}
        self.spatial_wave_points = []
        self.spatial_wave_file = None

    def _read_wave_source(self, value: object) -> None:
        self.clear_wave_data()
        if not value:
            return
        path = maybe_path(self.root, value)
        # ShorelineS reads SnapWave NetCDF directly from the runfile reference.
        if path is None or path.suffix.lower() == ".nc" or not path.exists():
            return
        if _is_numeric_table(path):
            data = read_numeric_table(path)
            if data.size == 0:
                return
            if _is_time_series(data, path):
                self.wave_timeseries[path.name] = _wave_timeseries_dataframe(data)
                self.wave_climate_file = path.name
            else:
                self.wave_climate = _wave_climate_dataframe(data)
                self.wave_climate_file = path.name
            return
        self.spatial_wave_file = normalize_file_name(value)
        root = self.root.resolve()
        for point in _read_point_list(path, strict=True):
            # The solver uses case-relative paths. Also accept index-relative names.
            name = point["file_name"].replace("\\", "/")
            point_path = root / name
            if not point_path.is_file():
                point_path = path.parent / name
            if not point_path.is_file():
                raise FileNotFoundError(f"{path}: missing wave station {point['file_name']}")
            point_path = point_path.resolve()
            point["file_name"] = (
                point_path.relative_to(root).as_posix() if point_path.is_relative_to(root)
                else point_path.as_posix()
            )
            data = read_numeric_table(point_path)
            if _is_time_series(data, point_path):
                self.wave_timeseries[point["file_name"]] = _wave_timeseries_dataframe(data)
            else:
                self.station_climates[point["file_name"]] = _wave_climate_dataframe(data)
            self.spatial_wave_points.append(point)

    def _read_water_level_source(self, value: object) -> None:
        self.water_levels = None
        self.water_level_file = None
        self.water_level_series = {}
        self.water_level_points = []
        self.water_level_list_file = None
        if not value:
            return
        path = maybe_path(self.root, value)
        if path is None or not path.exists():
            return
        if _is_numeric_table(path):
            data = read_numeric_table(path)
            if data.size == 0:
                return
            if _is_time_series(data, path):
                self.water_levels = _water_levels_dataframe(data)
            else:
                self.water_levels = _water_level_climate_dataframe(data)
            self.water_level_file = path.name
            return
        self.water_level_list_file = path.name
        for point in _read_point_list(path):
            point_path = maybe_path(path.parent, point["file_name"])
            if point_path is None or not point_path.exists():
                continue
            data = read_numeric_table(point_path)
            self.water_level_series[point["file_name"]] = (
                _water_levels_dataframe(data)
                if _is_time_series(data, point_path)
                else _water_level_climate_dataframe(data)
            )
            self.water_level_points.append(point)

    def _read_wind_source(self, value: object) -> None:
        self.wind = None
        self.wind_file = None
        self.wind_series = {}
        self.wind_points = []
        self.wind_list_file = None
        if not value:
            return
        path = maybe_path(self.root, value)
        if path is None or not path.exists():
            return
        if _is_numeric_table(path):
            data = read_numeric_table(path)
            if data.size == 0:
                return
            if _is_time_series(data, path):
                self.wind = _wind_timeseries_dataframe(data)
            else:
                self.wind = _wind_climate_dataframe(data)
            self.wind_file = path.name
            return
        self.wind_list_file = path.name
        for point in _read_point_list(path):
            point_path = maybe_path(path.parent, point["file_name"])
            if point_path is None or not point_path.exists():
                continue
            data = read_numeric_table(point_path)
            self.wind_series[point["file_name"]] = (
                _wind_timeseries_dataframe(data)
                if _is_time_series(data, point_path)
                else _wind_climate_dataframe(data)
            )
            self.wind_points.append(point)

    def _write_wave_climate(self, path: Path) -> None:
        self._write_wave_climate_data(path, self.wave_climate)

    def _write_wave_timeseries(self, path: Path, data: pd.DataFrame) -> None:
        if "time" not in data:
            self._write_wave_climate_data(path, data)
            return
        rows = (
            (yyyymmddhhmm(row.time), row.hs, row.tp, row.dir)
            for row in data.itertuples(index=False)
        )
        _write_rows(path, rows, first_col_int=True)

    def _write_wave_climate_data(self, path: Path, data: pd.DataFrame) -> None:
        cols = ["hs", "tp", "dir"] + (["prob"] if "prob" in data else [])
        _write_rows(path, data[cols].itertuples(index=False, name=None))

    def _write_spatial_point_list(
        self,
        path: Path,
        points: Sequence[BoundaryPoint],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as fid:
            for point in points:
                fid.write(
                    f"{point['file_name']} {point['x']:15.6f} {point['y']:15.6f}"
                    f" {point.get('hs_factor', 1.0):10.6f}"
                    f" {point.get('dir_offset', 0.0):10.6f}\n"
                )

    def _write_water_levels(self, path: Path, data: pd.DataFrame | None = None) -> None:
        data = self.water_levels if data is None else data
        optional = [col for col in ["htide", "vtide", "refdep", "prob"] if col in data]
        rows = []
        for row in data.itertuples(index=False):
            values = [yyyymmddhhmm(row.time), row.swl] if "time" in data else [row.swl]
            for col in optional:
                values.append(getattr(row, col))
            rows.append(values)
        _write_rows(path, rows, first_col_int="time" in data)

    def _write_wind(self, path: Path, data: pd.DataFrame | None = None) -> None:
        data = self.wind if data is None else data
        if "time" in data:
            rows = (
                (yyyymmddhhmm(row.time), row.uz, row.dir)
                for row in data.itertuples(index=False)
            )
            _write_rows(path, rows, first_col_int=True)
            return
        cols = ["uz", "dir"] + (["prob"] if "prob" in data else [])
        _write_rows(path, data[cols].itertuples(index=False, name=None))


def _is_numeric_table(path: Path) -> bool:
    try:
        read_numeric_table(path)
    except ValueError:
        return False
    return True


def _is_time_series(data: np.ndarray, path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix in {".wvt", ".wlt", ".wdt"}:
        return True
    return bool(data.size) and data[0, 0] > 1000


def _read_point_list(path: Path, *, strict: bool = False) -> list[BoundaryPoint]:
    points: list[BoundaryPoint] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("%", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            if strict:
                raise ValueError(f"{path}: expected a station filename and coordinates in {line!r}")
            continue
        try:
            x = float(parts[1])
            y = float(parts[2])
            file_name = parts[0]
            hs_factor = float(parts[3]) if len(parts) > 3 else 1.0
            dir_offset = float(parts[4]) if len(parts) > 4 else 0.0
        except ValueError:
            x = float(parts[0])
            y = float(parts[1])
            file_name = parts[2]
            hs_factor = float(parts[3]) if len(parts) > 3 else 1.0
            dir_offset = float(parts[4]) if len(parts) > 4 else 0.0
        points.append(
            {
                "file_name": file_name,
                "x": x,
                "y": y,
                "hs_factor": hs_factor,
                "dir_offset": dir_offset,
            }
        )
    return points


def _wave_climate_dataframe(data: NumericTableLike) -> pd.DataFrame:
    data = coerce_numeric_table(data, argument="data", min_columns=3)
    columns = ["hs", "tp", "dir"] + (["prob"] if data.shape[1] > 3 else [])
    df = pd.DataFrame(data[:, : len(columns)], columns=columns)
    if "prob" in df:
        df["prob"] = normalize_probabilities(df["prob"])
    return df


def _wave_timeseries_dataframe(data: NumericTableLike) -> pd.DataFrame:
    data = coerce_numeric_table(data, argument="data", min_columns=4)
    df = pd.DataFrame(
        {
            "time": [parse_compact_datetime(value) for value in data[:, 0]],
            "hs": data[:, 1],
            "tp": data[:, 2],
            "dir": data[:, 3],
        }
    )
    if data.shape[1] > 4:
        df["prob"] = normalize_probabilities(data[:, 4])
    return df


def _water_levels_dataframe(data: NumericTableLike) -> pd.DataFrame:
    data = coerce_numeric_table(data, argument="data", min_columns=2)
    payload = {
        "time": [parse_compact_datetime(value) for value in data[:, 0]],
        "swl": data[:, 1],
    }
    if data.shape[1] > 2:
        payload["htide"] = data[:, 2]
    if data.shape[1] > 3:
        payload["vtide"] = data[:, 3]
    if data.shape[1] > 4:
        payload["refdep"] = data[:, 4]
    if data.shape[1] > 5:
        payload["prob"] = normalize_probabilities(data[:, 5])
    return pd.DataFrame(payload)


def _water_level_climate_dataframe(data: NumericTableLike) -> pd.DataFrame:
    data = coerce_numeric_table(data, argument="data", min_columns=1)
    payload = {"swl": data[:, 0]}
    if data.shape[1] == 2:
        payload["prob"] = normalize_probabilities(data[:, 1])
        return pd.DataFrame(payload)
    if data.shape[1] > 1:
        payload["htide"] = data[:, 1]
    if data.shape[1] > 2:
        payload["vtide"] = data[:, 2]
    if data.shape[1] > 3:
        payload["refdep"] = data[:, 3]
    if data.shape[1] == 5:
        payload["prob"] = normalize_probabilities(data[:, 4])
    return pd.DataFrame(payload)


def _wind_timeseries_dataframe(data: NumericTableLike) -> pd.DataFrame:
    data = coerce_numeric_table(data, argument="data", min_columns=3)
    payload = {
        "time": [parse_compact_datetime(value) for value in data[:, 0]],
        "uz": data[:, 1],
        "dir": data[:, 2],
    }
    if data.shape[1] > 3:
        payload["prob"] = normalize_probabilities(data[:, 3])
    return pd.DataFrame(payload)


def _wind_climate_dataframe(data: NumericTableLike) -> pd.DataFrame:
    data = coerce_numeric_table(data, argument="data", min_columns=2)
    payload = {"uz": data[:, 0], "dir": data[:, 1]}
    if data.shape[1] > 2:
        payload["prob"] = normalize_probabilities(data[:, 2])
    return pd.DataFrame(payload)


def _write_rows(
    path: Path,
    rows: Iterable[Sequence[object]],
    first_col_int: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fid:
        for row in rows:
            values = list(row)
            if first_col_int:
                first = f"{int(values[0]):12d}"
                rest = "".join(f"{float(v):15.6f}" for v in values[1:])
                fid.write(first + rest + "\n")
            else:
                fid.write("".join(f"{float(v):15.6f}" for v in values) + "\n")


def _covers(
    data: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
    label: str | None,
) -> tuple[bool, str]:
    if data is None or "time" not in data:
        return True, ""
    times = pd.to_datetime(data["time"])
    if times.empty:
        return False, f"{label} has no time records"
    if times.min() > start or times.max() < end:
        return False, f"{label} does not cover {start.date()} through {end.date()}"
    return True, ""
