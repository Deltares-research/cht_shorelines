import re

import numpy as np

from .io import MatlabCell

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_TOKEN = re.compile(rf"{_NUMBER}|repmat|(?i:nan)\b|[^\s]")
_MAX_VALUES = 1_000_000


class ShorelinesOutput:
    def __init__(self) -> None:
        pass


def _parse_geometry_literal(source: str, key: str, *, solver_log: bool = False):
    if source.strip() == "{}":
        return []
    try:
        reader = _GeometryLiteral(source)
        if reader.peek == "{" and key == "xyout":
            reader.take()
            rows = [[]]
            while reader.peek != "}":
                if reader.peek in {",", ";"}:
                    if reader.take() == ";":
                        rows.append([])
                else:
                    rows[-1].append(reader.term())
            reader.take("}")
            cells = [table for row in rows for table in row]
            if not cells:
                coordinates = []
            elif all(table.size == 1 for table in cells):
                coordinates = _explicit_grids(
                    [np.array([[table.item() for table in row] for row in rows])],
                )
            else:
                if len(rows) > 1 and any(len(row) > 1 for row in rows):
                    raise ValueError("use a row or column cell vector of explicit grids")
                coordinates = _explicit_grids(cells, transpose_square=solver_log)
        else:
            table = reader.term()
            width = 4 if key == "xyout" else 2
            if key == "xyout" and table.size and table.shape[1] == 2:
                coordinates = _explicit_grids([table])
            elif table.size and (
                table.shape[1] != width or not np.isfinite(table).all()
            ):
                raise ValueError(f"expected a finite table with {width} columns")
            else:
                coordinates = table.tolist() if table.size else []
        if reader.peek is not None:
            raise ValueError(f"unexpected token {reader.peek!r}")
        return coordinates
    except ValueError as exc:
        raise ValueError(f"{key}: {exc}") from exc


def _explicit_grids(tables, *, transpose_square=False):
    grids = []
    for table in tables:
        # struct2log transposes matrices in cells, even square two-node grids.
        if table.shape[0] == 2 and (table.shape[1] > 2 or (transpose_square and table.shape[1] == 2)):
            table = table.T
        if table.shape[1] != 2 or not len(table):
            raise ValueError("each explicit grid needs an N-by-2 coordinate matrix")
        separators = np.isnan(table).all(axis=1)
        if not np.isfinite(table[~separators]).all():
            raise ValueError("grid coordinates must be finite except for NaN NaN separator rows")
        start = 0
        for stop in (*np.flatnonzero(separators), len(table)):
            if stop > start:
                grids.append(table[start:stop])
            start = stop + 1
    return MatlabCell(grids) if grids else []


class _GeometryLiteral:
    """Read numeric literals, ranges, and repmat without executing MATLAB code."""

    def __init__(self, source: str):
        self.tokens = iter(_TOKEN.findall(source))
        self.peek = next(self.tokens, None)

    def take(self, expected: str | None = None) -> str:
        token = self.peek
        if token is None or (expected is not None and token != expected):
            raise ValueError(f"expected {expected or 'a value'}, found {token!r}")
        self.peek = next(self.tokens, None)
        return token

    def number(self) -> float:
        token = self.take()
        if not re.fullmatch(_NUMBER, token):
            raise ValueError(f"expected a number, found {token!r}")
        value = float(token)
        if not np.isfinite(value):
            raise ValueError("coordinates must be finite")
        return value

    def term(self) -> np.ndarray:
        if self.peek == "[":
            table = self.matrix()
        elif self.peek == "repmat":
            self.take()
            self.take("(")
            block = self.term()
            self.take(",")
            counts = self.term().ravel()
            if len(counts) == 1 and self.peek == ",":
                self.take()
                counts = np.append(counts, self.number())
            self.take(")")
            if len(counts) == 1:
                counts = np.repeat(counts, 2)
            if (
                len(counts) != 2 or not np.isfinite(counts).all() or np.any(counts < 1)
                or np.any(counts != np.floor(counts))
                or not block.size or counts[0] * counts[1] * block.size > _MAX_VALUES
            ):
                raise ValueError("invalid repmat dimensions")
            table = np.tile(block, tuple(int(count) for count in counts))
        else:
            if self.peek is not None and self.peek.lower() == "nan":
                self.take()
                return np.array([[np.nan]])
            start = self.number()
            table = np.array([[start]])
            if self.peek == ":":
                self.take()
                end = self.number()
                step = 1.0
                if self.peek == ":":
                    self.take()
                    step, end = end, self.number()
                if step == 0:
                    raise ValueError("range step cannot be zero")
                intervals = (end - start) / step
                if intervals >= _MAX_VALUES:
                    raise ValueError("coordinate range exceeds the supported size")
                count = int(np.floor(intervals + 1e-10)) + 1 if intervals >= 0 else 0
                table = (start + step * np.arange(count)).reshape(1, -1)
        if self.peek == "'":
            self.take()
            table = table.T
        return table

    def matrix(self) -> np.ndarray:
        self.take("[")
        rows = []
        blocks = []
        while self.peek != "]":
            if self.peek == ",":
                self.take()
            elif self.peek == ";":
                self.take()
                if blocks:
                    rows.append(np.hstack(blocks))
                    blocks = []
            else:
                blocks.append(self.term())
        self.take("]")
        if blocks:
            rows.append(np.hstack(blocks))
        return np.vstack(rows) if rows else np.empty((0, 0))
