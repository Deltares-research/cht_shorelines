from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .io import (
    DatetimeLike,
    NumericTableLike,
    PathLike,
    RecordDataLike,
    ShorelinesModelProtocol,
    coerce_numeric_table,
    dataframe_from_records,
    normalize_file_name,
    read_numeric_table,
    write_numeric_table,
    yyyymmdd,
)


class NourishmentFileError(ValueError):
    """A beach nourishment file is not a valid .nor table."""


def require_nor_file(filename: PathLike) -> Path:
    """Require a .nor filename for beach nourishment data."""
    path = Path(filename)
    if path.suffix.lower() != ".nor":
        raise NourishmentFileError(f"{filename}: beach nourishments require a .nor file.")
    return path


def read_nourishment_table(path: PathLike) -> np.ndarray:
    """Read the endpoints, dates, and total volume of each beach nourishment."""
    path = require_nor_file(path)
    try:
        rows = read_numeric_table(path)
    except ValueError as exc:
        raise NourishmentFileError(str(exc)) from exc
    if rows.size and (rows.shape[1] != 7 or not np.isfinite(rows).all()):
        raise NourishmentFileError(
            f"{path}: expected seven finite columns (x1, y1, x2, y2, start date, end date, volume)."
        )
    return rows


class ShorelinesNourishments:
    def __init__(self, model: ShorelinesModelProtocol | None = None) -> None:
        self.model = model
        self.nourishments = None
        self.nourishment_file = None
        self.shoreface_nourishments = None
        self.shoreface_file = None

    @property
    def root(self) -> Path:
        """
        Return the case root directory.

        Returns
        -------
        pathlib.Path
            Directory used to resolve and write nourishment files.
        """
        if self.model is not None:
            return Path(self.model.path)
        return Path.cwd()

    def set_nourishments(
        self,
        data: RecordDataLike,
        file_name: PathLike = "nourishments.nor",
    ) -> None:
        """Set nourishment rows.

        Required columns: xstart, ystart, xend, yend, tstart, tend, totalvolume.
        Dates may be strings, datetime-like values, or yyyymmdd integers.
        """
        file_name = normalize_file_name(file_name)
        require_nor_file(file_name)
        self.nourishments = dataframe_from_records(
            data, ["xstart", "ystart", "xend", "yend", "tstart", "tend", "totalvolume"]
        )
        self.nourishment_file = file_name
        if self.model is not None:
            variables = self.model.input.variables
            variables.nourish = 1
            variables.norfile = self.nourishment_file

    def set_shoreface_nourishments(
        self,
        data: NumericTableLike,
        file_name: PathLike = "shoreface.fnor",
    ) -> None:
        """
        Set shoreface nourishment data.

        Parameters
        ----------
        data : array-like
            Numeric table describing shoreface nourishments.
        file_name : str or pathlib.Path, default "shoreface.fnor"
            Output file name.
        """
        self.shoreface_nourishments = coerce_numeric_table(data, argument="data")
        self.shoreface_file = normalize_file_name(file_name)
        if self.model is not None:
            variables = self.model.input.variables
            variables.fnourish = 1
            variables.fnorfile = self.shoreface_file

    def read(self) -> None:
        """
        Read nourishment inputs from the attached model.

        Notes
        -----
        Nourishment tables are loaded from files referenced in the runfile when
        those files exist.
        """
        variables = getattr(self.model.input, "variables", None) if self.model else None
        if variables is None:
            return
        nourishment_file = ""
        if getattr(variables, "norfile", ""):
            nourishment_file = variables.norfile
        else:
            legacy = getattr(variables, "ldbnourish", "") or getattr(variables, "ldbnour", "")
            if str(legacy).lower().endswith(".nor"):
                nourishment_file = legacy
        if nourishment_file:
            path = self.root / require_nor_file(nourishment_file)
            if path.exists():
                data = read_nourishment_table(path)
                if data.size:
                    self.nourishments = pd.DataFrame(
                        {
                            "xstart": data[:, 0],
                            "ystart": data[:, 1],
                            "xend": data[:, 2],
                            "yend": data[:, 3],
                            "tstart": [str(int(value)) for value in data[:, 4]],
                            "tend": [str(int(value)) for value in data[:, 5]],
                            "totalvolume": data[:, 6],
                        }
                    )
                    self.nourishment_file = nourishment_file

        shoreface_file = getattr(variables, "fnorfile", "")
        if shoreface_file:
            path = self.root / shoreface_file
            if path.exists():
                self.shoreface_nourishments = read_numeric_table(path)
                self.shoreface_file = shoreface_file

    def write_nourishment_file(self) -> None:
        """Write the beach nourishment table and register its .nor reference."""
        if self.nourishments is not None:
            file_name = self.nourishment_file or "nourishments.nor"
            path = self.root / require_nor_file(file_name)
            rows = []
            for row in self.nourishments.itertuples(index=False):
                rows.append(
                    [
                        row.xstart,
                        row.ystart,
                        row.xend,
                        row.yend,
                        _date_or_int(row.tstart),
                        _date_or_int(row.tend),
                        row.totalvolume,
                    ]
                )
            _write_nor(
                path,
                rows,
                "%     xstart     ystart       xend       yend     tstart       tend  totalvolume",
            )
            if self.model is not None:
                self.model.input.variables.norfile = file_name

    def write(self) -> None:
        """Write the beach and shoreface nourishment inputs to disk."""
        self.write_nourishment_file()
        self.write_shoreface_nourishment_file()

    def write_shoreface_nourishment_file(self) -> None:
        """Write the shoreface table and register its .fnor reference."""
        if self.shoreface_nourishments is not None:
            file_name = self.shoreface_file or "shoreface.fnor"
            write_numeric_table(self.root / file_name, self.shoreface_nourishments, fmt="{:.15g}")
            if self.model is not None:
                self.model.input.variables.fnorfile = file_name


def _date_or_int(value: DatetimeLike | int) -> int:
    if isinstance(value, int):
        return value
    text = str(value)
    if text.isdigit() and len(text) == 8:
        return int(text)
    return yyyymmdd(value)


def _write_nor(
    path: Path,
    rows: Iterable[Sequence[float | int]],
    header: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fid:
        fid.write(header + "\n")
        for row in rows:
            fid.write(
                f"{row[0]:12.1f} {row[1]:12.1f} {row[2]:12.1f} {row[3]:12.1f}"
                f" {int(row[4]):10d} {int(row[5]):10d} {row[6]:12.1f}\n"
            )
