from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from cht_shorelines.input import ShorelinesInput
from cht_shorelines.io import (
    coerce_numeric_table,
    dataframe_from_records,
    matlab_repr,
    maybe_path,
    normalize_file_name,
    normalize_probabilities,
    parse_compact_datetime,
    read_numeric_table,
    read_xy,
    split_xy_sections,
    write_numeric_table,
    write_xy,
    xy_columns_to_sections,
    yyyymmdd,
    yyyymmddhhmm,
)


def test_numeric_and_xy_roundtrip_helpers(tmp_path):
    table_path = tmp_path / "table.txt"
    xy_path = tmp_path / "coast.ldb"
    coordinates = [
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[2.0, 2.0], [3.0, 3.0]]),
    ]

    write_numeric_table(table_path, [[1.0, 2.0], [3.0, 4.0]], header="% header")
    write_xy(xy_path, coordinates)

    table = read_numeric_table(table_path)
    coast = read_xy(xy_path)

    np.testing.assert_allclose(table, np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_allclose(
        coast,
        np.array([[0.0, 0.0], [1.0, 1.0], [np.nan, np.nan], [2.0, 2.0], [3.0, 3.0]]),
    )


def test_read_legacy_shorelines_runfile_keys_and_values(tmp_path):
    inp = ShorelinesInput(tmp_path, "input.txt")
    inp.runfile_path.write_text(
        "Hso=1.5;\n"
        "LDBcoastline=load('..\\data\\curved_coastline.ldb');\n"
        "boundary_condition_start='Closed';\n"
        "dt=1/365/2;\n"
        "dtdune=1/365/24;\n"
        "XYoffset=[0,0];\n"
        "Windclimfile='wind.wnd';\n",
        encoding="utf-8",
    )
    inp.read()
    variables = inp.variables
    assert variables.hso == 1.5
    assert variables.ldbcoastline == "../data/curved_coastline.ldb"
    assert variables.boundaryconditionstart == "Closed"
    assert variables.dt == pytest.approx(1 / 365 / 2)
    assert variables.dtdune == pytest.approx(1 / 365 / 24)
    assert variables.xyoffset == [0, 0]
    assert variables.Windclimfile == "wind.wnd"
    assert "LDBcoastline" not in inp.to_dict()


def test_write_legacy_beach_nourishment_as_norfile(tmp_path):
    inp = ShorelinesInput(tmp_path, "input.txt")
    inp.runfile_path.write_text("ldbnourish = 'beach.NOR'\n", encoding="utf-8")
    inp.read()
    inp.write()

    runfile = inp.runfile_path.read_text(encoding="utf-8")
    assert "norfile = 'beach.NOR'\n" in runfile
    assert "ldbnourish =" not in runfile


def test_read_comma_separated_numeric_table(tmp_path):
    path = tmp_path / "station.wvt"
    path.write_text(
        "% time, Hs, Tp, Dir\n"
        "201108010000,0.60, 6.27,340.10\n"
        "201108010300, 0.57, 4.94, 340.10 % comment\n"
    )

    np.testing.assert_array_equal(
        read_numeric_table(path),
        [[201108010000, 0.60, 6.27, 340.10], [201108010300, 0.57, 4.94, 340.10]],
    )


def test_read_numeric_table_reports_empty_comma_field(tmp_path):
    path = tmp_path / "station.wvt"
    path.write_text("% header\n201108010000,0.60,,340.10\n")

    with pytest.raises(ValueError, match=r"station\.wvt:2:"):
        read_numeric_table(path)


def test_io_helpers_validate_and_normalize_inputs(tmp_path):
    data = dataframe_from_records([{"HS": 1.0, "TP": 5.0, "DIR": 270.0}], ["hs", "tp", "dir"])
    assert list(data.columns) == ["hs", "tp", "dir"]

    dt = parse_compact_datetime(200001020304)
    assert yyyymmdd(dt) == 20000102
    assert yyyymmddhhmm(dt) == 200001020304

    probs = normalize_probabilities([20.0, 30.0, 50.0])
    np.testing.assert_allclose(probs, np.array([0.2, 0.3, 0.5]))

    path = maybe_path(tmp_path, "inner/file.txt")
    assert path == tmp_path / "inner" / "file.txt"
    assert normalize_file_name(Path("case.txt")) == "case.txt"

    matrix = coerce_numeric_table([1.0, 2.0, 3.0])
    np.testing.assert_allclose(matrix, np.array([[1.0], [2.0], [3.0]]))

    sections = xy_columns_to_sections([0.0, 1.0, np.nan, 2.0], [0.0, 1.0, np.nan, 2.0])
    np.testing.assert_allclose(
        sections,
        np.array([[0.0, 0.0], [1.0, 1.0], [np.nan, np.nan], [2.0, 2.0]]),
    )

    split = split_xy_sections(np.array([[0.0, 0.0], [np.nan, np.nan], [1.0, 1.0]]))
    assert isinstance(split, list)
    assert len(split) == 2

    with pytest.raises(TypeError):
        write_xy(tmp_path / "bad.ldb", [[0.0, 0.0], [1.0, 1.0]])


def test_matlab_repr_rejects_structs():
    with pytest.raises(TypeError):
        matlab_repr({"a": 1})


def test_shorelines_input_write_and_read_roundtrip(tmp_path):
    inp = ShorelinesInput(root=tmp_path, runfile="case.txt")
    inp.variables.trform = "CERC"
    inp.variables.randomseed = 42
    inp.variables.xlimits = [0.0, 100.0]
    inp.variables.structtype = [["Closed", -6000], ["Angleconstant", 300]]

    inp.write()

    reloaded = ShorelinesInput(root=tmp_path, runfile="case.txt")
    reloaded.read()

    assert reloaded.runfile_path == tmp_path / "case.txt"
    assert reloaded.variables.trform == "CERC"
    assert reloaded.variables.randomseed == 42
    assert reloaded.variables.xlimits == [0.0, 100.0]
    assert reloaded.variables.structtype == [["Closed", -6000], ["Angleconstant", 300]]


def test_matlab_cells_keep_row_shape_and_literal_content_on_save(tmp_path):
    inp = ShorelinesInput(tmp_path, "case.txt")
    inp.runfile_path.write_text(
        "ldbplot = {'first coast.xy' 'Survey 1' 'k--'; ...\n"
        "           'second coast.xy', 'Survey, day 2; O''Brien', 'r-'}\n"
        "slplot = {'2020-01-01' 'Survey 1' 'b-'; '2021-01-01', 'Survey 2', 'r-'}\n"
        "other_cells = {1, [1 2; 3 4]; 2, {3, 4}}\n"
        "cell_vector = {'a', 'b'}\n"
        "empty_cells = {}\n"
    )
    inp.read()
    inp.write("saved.txt")
    saved = inp.runfile_path.read_text()
    assert "ldbplot = {'first coast.xy', 'Survey 1', 'k--'; 'second coast.xy', 'Survey, day 2; O''Brien', 'r-'}\n" in saved
    assert "slplot = {'2020-01-01', 'Survey 1', 'b-'; '2021-01-01', 'Survey 2', 'r-'}\n" in saved
    assert "other_cells = {1, [1 2; 3 4]; 2, {3, 4}}\n" in saved
    assert "cell_vector = {'a', 'b'}\n" in saved
    assert "empty_cells = {}\n" in saved
    inp.read()
    inp.write()
    assert inp.runfile_path.read_text() == saved


def test_wave_input_serializes_only_the_active_source(tmp_path):
    inp = ShorelinesInput(tmp_path, "static.txt")
    inp.variables.hso = 2.5
    inp.variables.spread = 0
    inp.write()
    static = inp.runfile_path.read_text()
    assert "hso = 2.5\n" in static
    assert "spread = 0\n" in static
    assert "wvcfile =" not in static
    assert "waveclimfile =" not in static

    inp.variables.waveclimfile = "legacy.wvc"
    inp.variables.wvdfile = "runup.wvd"
    inp.write("climate.txt")
    climate = inp.runfile_path.read_text()
    assert "wvcfile = 'legacy.wvc'\n" in climate
    assert "wvdfile = 'runup.wvd'\n" in climate
    assert "waveclimfile =" not in climate
    for key in ("hso", "tper", "phiw0", "spread"):
        assert f"{key} =" not in climate

    inp.variables.wvcfile = "waves.wvt"
    inp.write("series.txt")
    series = inp.runfile_path.read_text()
    assert "wvcfile = 'waves.wvt'\n" in series
    assert "legacy.wvc" not in series
    assert inp.variables.hso == 2.5

    inp.read("series.txt")
    assert inp.variables.waveclimfile == ""
    inp.read("static.txt")
    assert inp.variables.wvcfile == ""
    assert inp.variables.hso == 2.5


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("[0,0,100,10; 100,10,200,30]", "[0 0 100 10; 100 10 200 30]"),
        ("[0,0, ...\n 100,10]", "[0 0 100 10]"),
        (
            "{[0 0; 20 1; 100 10], ...\n [100 200 300; 10 30 40]}",
            "{[0 0; 20 1; 100 10]; [100 10; 200 30; 300 40]}",
        ),
        ("{[repmat(1000,[3 1]), [-50:50:50]']}", "{[1000 -50; 1000 0; 1000 50]}"),
        ("{0,1; 2,3}", "{[0 1; 2 3]}"),
        ("[0 1; 20 2; NaN NaN; 30 3; 40 4]", "{[0 1; 20 2]; [30 3; 40 4]}"),
        ("{[0 20 NaN 30 40; 1 2 NaN 3 4]}", "{[0 1; 20 2]; [30 3; 40 4]}"),
        ("{}", "[]"),
    ],
)
def test_output_geometry_runfile_roundtrip(tmp_path, source, expected):
    inp = ShorelinesInput(tmp_path, "case.txt")
    inp.runfile_path.write_text(f"XYout = {source};\nxyprofiles = [0,-200; 0,200];\n")
    inp.read()
    inp.write("saved.txt")
    text = inp.runfile_path.read_text()
    assert f"xyout = {expected}\n" in text
    assert "xyprofiles = [0 -200; 0 200]\n" in text
    inp.read()
    inp.write()
    written = inp.runfile_path.read_text()
    assert f"xyout = {expected}\n" in written
    assert "xyprofiles = [0 -200; 0 200]\n" in written


def test_read_output_geometry_from_solver_log(tmp_path):
    inp = ShorelinesInput(tmp_path, "logfile.txt")
    inp.runfile_path.write_text(
        "%%%%%%%%%%% S %%%%%%%%%%%%%%\n"
        " xyout = { [ 1000 1000 1000 ...\n"
        "            -50 0 50 ] [ 10 20 ...\n"
        "            30 40 ] [ 60 70 ] }\n"
        " xyprofiles = [ 20 30 ...\n"
        "                40 50 ]\n"
    )

    inp.read()
    inp.write("saved.txt")

    runfile = inp.runfile_path.read_text()
    assert "xyout = {[1000 -50; 1000 0; 1000 50]; [10 30; 20 40]; [60 70]}\n" in runfile
    assert "xyprofiles = [20 30; 40 50]\n" in runfile


def test_read_nan_separated_grid_from_solver_log(tmp_path):
    inp = ShorelinesInput(tmp_path, "logfile.txt")
    inp.runfile_path.write_text(
        "%%%%%%%%%%% S %%%%%%%%%%%%%%\n"
        "xyout = [0 1 ...\n20 2 ...\nNaN NaN ...\n30 3 ...\n40 4]\n"
    )
    inp.read()
    inp.write("saved.txt")
    assert "xyout = {[0 1; 20 2]; [30 3; 40 4]}\n" in inp.runfile_path.read_text()


def test_output_grid_rejects_partially_missing_coordinates(tmp_path):
    inp = ShorelinesInput(tmp_path, "case.txt")
    inp.runfile_path.write_text("xyout = [0 1; NaN 2; 30 3]\n")
    with pytest.raises(ValueError, match="xyout: .*NaN"):
        inp.read()


def test_read_inline_coastline_from_solver_log(tmp_path):
    from cht_shorelines import Shorelines

    (tmp_path / "logfile.txt").write_text(
        "%%%%%%%%%%% S %%%%%%%%%%%%%%\n"
        " ldbcoastline = [ 0 -1000 ...\n"
        "                  1000 0 ...\n"
        "                  0 1000 ]\n"
        " xmc = [0 0]\n ymc = [-1000 1000]\n"
    )
    model = Shorelines(tmp_path, mode="r", runfile="logfile.txt")
    np.testing.assert_array_equal(model.grid.coastline, [[0, -1000], [1000, 0], [0, 1000]])
    assert model.grid.coastline_file is None


def test_write_omits_empty_runup_location_files(tmp_path):
    inp = ShorelinesInput(tmp_path, "case.txt")
    inp.variables.watfile = "tide.wat"
    inp.variables.wvdfile = "waves.wvd"
    inp.write()
    runfile = inp.runfile_path.read_text()
    assert "watfile = 'tide.wat'" in runfile
    assert "wvdfile = 'waves.wvd'" in runfile
    assert "watlocfile =" not in runfile
    assert "WaveLocfile =" not in runfile
    inp.variables.watlocfile = "water.xy"
    inp.variables.WaveLocfile = "waves.xy"
    inp.write("locations.txt")
    runfile = inp.runfile_path.read_text()
    assert "watlocfile = 'water.xy'" in runfile
    assert "WaveLocfile = 'waves.xy'" in runfile
    inp.read("case.txt")
    assert inp.variables.watlocfile == inp.variables.WaveLocfile == ""


def test_legacy_wave_climate_loads_through_the_model(tmp_path):
    from cht_shorelines import Shorelines

    (tmp_path / "legacy.wvc").write_text("2 6 270\n")
    (tmp_path / "case.txt").write_text("waveclimfile = 'legacy.wvc'\n")

    model = Shorelines(tmp_path, mode="r", runfile="case.txt")

    assert model.wave_boundary_conditions.wave_climate_file == "legacy.wvc"
    model.write()
    assert "wvcfile = 'legacy.wvc'\n" in model.input.runfile_path.read_text()


@pytest.mark.parametrize("slope", [0.03, 0.05])
def test_pilarczyk_omitted_and_explicit_parameters(tmp_path, slope):
    inp = ShorelinesInput(tmp_path, "case.txt")
    inp.variables.trform = "Pilarczyk"
    inp.write()
    implicit = inp.runfile_path.read_text()
    assert not any(line.startswith(("tanbeta =", "bedmixingfactor =")) for line in implicit.splitlines())

    inp.variables.tanbeta = slope
    inp.variables.bedmixingfactor = 0.0
    inp.write("explicit.txt")
    assert f"tanbeta = {slope}\n" in inp.runfile_path.read_text()
    assert "bedmixingfactor = 0\n" in inp.runfile_path.read_text()
    inp.read("case.txt")
    assert inp.variables.tanbeta is None and inp.variables.bedmixingfactor is None
    inp.read("explicit.txt")
    assert inp.variables.tanbeta == slope and inp.variables.bedmixingfactor == 0
