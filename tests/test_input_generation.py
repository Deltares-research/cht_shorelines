import pytest


def test_matlab_repr_scalars_vectors_matrices_and_cells():
    np = pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    from cht_shorelines.io import matlab_repr

    assert matlab_repr("CERC") == "'CERC'"
    assert matlab_repr(True) == "1"
    assert matlab_repr([]) == "[]"
    assert matlab_repr({}) == "{}"
    assert matlab_repr([1, 2.5, np.nan]) == "[1 2.5 NaN]"
    assert matlab_repr(np.array([[1, 2], [3, 4]])) == "[1 2; 3 4]"
    assert matlab_repr([["Closed", -6000], ["Angleconstant", 300]]) == (
        "{'Closed', -6000; 'Angleconstant', 300}"
    )


def test_minimal_case_writes_runfile_and_attribute_files(tmp_path):
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyproj")
    from cht_shorelines import Shorelines

    model = Shorelines(root=tmp_path, runfile="case.txt")
    model.input.variables.reftime = "2000-01-01"
    model.input.variables.endofsimulation = "2000-01-03"
    model.input.variables.tc = 0
    model.input.variables.dt = 0.01
    model.input.variables.trform = "CERC"
    model.grid.set_coastline(
        [np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 10.0]])]
    )
    model.wave_boundary_conditions.set_timeseries(
        pd.DataFrame(
            {
                "time": ["2000-01-01 00:00", "2000-01-02 00:00", "2000-01-03 00:00"],
                "hs": [1.0, 1.2, 1.1],
                "tp": [6.0, 6.5, 6.2],
                "dir": [300.0, 305.0, 310.0],
            }
        )
    )

    model.write()
    runner = model.write_matlab_runner()

    runfile = (tmp_path / "case.txt").read_text()
    assert "ldbcoastline = 'coastline.ldb'" in runfile
    assert "wvcfile = 'waves.wvt'" in runfile
    assert "trform = 'CERC'" in runfile
    assert (tmp_path / "coastline.ldb").exists()
    assert "200001010000" in (tmp_path / "waves.wvt").read_text()
    assert runner.name == "run_case.m"
    assert "runShorelineS('case.txt')" in runner.read_text()


def test_relocated_case_preserves_files_crs_and_spatial_coast_angles(tmp_path):
    np = pytest.importorskip("numpy")
    from cht_shorelines import Shorelines

    original = tmp_path / "original"
    destination = tmp_path / "new"
    model = Shorelines(original, crs=28992, runfile="case.txt")
    coast = np.array([[71385, 450435], [71920, 451495]])
    model.grid.set_coastline(coast)
    model.input.variables.phif = [[71385, 450435, 312], [71920, 451495, 300]]
    model.write()
    original_input = (original / "case.txt").read_bytes()

    model.path = destination
    model.input.variables.ds0 = 75
    model.write()
    assert (original / "case.txt").read_bytes() == original_input
    assert "phif = [71385 450435 312; 71920 451495 300]" in (
        destination / "case.txt"
    ).read_text()

    reopened = Shorelines(destination, mode="r", runfile="case.txt")
    assert reopened.crs.to_epsg() == 28992
    assert reopened.input.variables.ds0 == 75
    np.testing.assert_array_equal(reopened.grid.coastline, coast)
    np.testing.assert_array_equal(reopened.input.variables.phif, model.input.variables.phif)


def test_spatial_wave_list_and_nourishments(tmp_path):
    pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyproj")
    from cht_shorelines import Shorelines

    model = Shorelines(root=tmp_path, runfile="spatial.txt")
    wave_data = pd.DataFrame(
        {
            "time": ["2000-01-01", "2000-01-02"],
            "hs": [0.8, 0.9],
            "tp": [5.0, 5.2],
            "dir": [280.0, 285.0],
        }
    )
    model.wave_boundary_conditions.set_spatial_timeseries(
        [
            {"data": wave_data, "x": 0.0, "y": 0.0, "file_name": "wvt/a.wvt"},
            {
                "data": wave_data,
                "x": 100.0,
                "y": 50.0,
                "file_name": "wvt/b.wvt",
                "hs_factor": 0.9,
                "dir_offset": 2.0,
            },
        ],
        list_file="waves_list.wvt",
    )
    model.nourishments.set_nourishments(
        [
            {
                "xstart": 0.0,
                "ystart": 0.0,
                "xend": 100.0,
                "yend": 0.0,
                "tstart": "2000-01-01",
                "tend": "2000-12-01",
                "totalvolume": 120000.0,
            }
        ],
        file_name="nourish.nor",
    )

    model.write()

    assert "wvt/a.wvt" in (tmp_path / "waves_list.wvt").read_text()
    assert (tmp_path / "wvt" / "a.wvt").exists()
    assert "20000101" in (tmp_path / "nourish.nor").read_text()
    runfile = (tmp_path / "spatial.txt").read_text()
    assert "wvcfile = 'waves_list.wvt'" in runfile
    assert "norfile = 'nourish.nor'" in runfile
    assert "ldbnourish =" not in runfile


def test_import_station_climates_survives_removal_of_source_tree(tmp_path):
    import pandas as pd
    from cht_shorelines import Shorelines

    source = tmp_path / "source"
    stations = source / "data"
    stations.mkdir(parents=True)
    index = source / "stations.wvc"
    index.write_text("data\\west.wvc 100 200\ndata\\east.wvc 300 400\n")
    (stations / "west.wvc").write_text("1 6 300 0.25\n2 7 310 0.75\n")
    model = Shorelines(tmp_path / "case", runfile="case.txt")
    waves = model.wave_boundary_conditions
    with pytest.raises(FileNotFoundError, match="east.wvc"):
        waves.import_spatial_climate(index)
    assert not waves.spatial_wave_points
    (stations / "east.wvc").write_text("1.5 8 270 1\n")
    waves.import_spatial_climate(index)
    source.rename(tmp_path / "unavailable")
    model.write()
    reopened = Shorelines(model.path, mode="r", runfile="case.txt")
    reopened.path = tmp_path / "second"
    reopened.write()
    second = Shorelines(reopened.path, mode="r", runfile="case.txt")
    assert second.wave_boundary_conditions.spatial_wave_points == waves.spatial_wave_points
    for name in ("west.wvc", "east.wvc"):
        pd.testing.assert_frame_equal(second.wave_boundary_conditions.station_climates[name],
                                      waves.station_climates[name])


def test_import_station_timeseries_survives_removal_of_source_tree(tmp_path):
    import pandas as pd
    from cht_shorelines import Shorelines

    source = tmp_path / "source"
    source.mkdir()
    index = source / "stations.wvt"
    index.write_text("west.wvt 100 200\neast.wvt 300 400\n")
    (source / "west.wvt").write_text("202001010000 1 6 300\n202001020000 2 7 310\n")
    (source / "east.wvt").write_text("202001010000 1.5 8 270\n202001020000 2 8 280\n")
    model = Shorelines(tmp_path / "case", runfile="case.txt")
    waves = model.wave_boundary_conditions
    waves.import_spatial_timeseries(index)
    source.rename(tmp_path / "unavailable")
    model.write()
    reopened = Shorelines(model.path, mode="r", runfile="case.txt")
    assert reopened.wave_boundary_conditions.spatial_wave_points == waves.spatial_wave_points
    for name in ("west.wvt", "east.wvt"):
        pd.testing.assert_frame_equal(reopened.wave_boundary_conditions.wave_timeseries[name],
                                      waves.wave_timeseries[name])


def test_import_wave_stations_can_share_a_climate_file(tmp_path):
    from cht_shorelines import Shorelines

    source = tmp_path / "source"
    source.mkdir()
    (source / "climate.wvc").write_text("1 6 300 1\n")
    index = source / "stations.wvc"
    index.write_text("climate.wvc 100 200\nclimate.wvc 300 400\n")
    model = Shorelines(tmp_path / "case", runfile="case.txt")
    model.wave_boundary_conditions.import_spatial_climate(index)
    model.write()
    reopened = Shorelines(model.path, mode="r", runfile="case.txt")
    assert len(reopened.wave_boundary_conditions.spatial_wave_points) == 2
    assert list(reopened.wave_boundary_conditions.station_climates) == ["climate.wvc"]
