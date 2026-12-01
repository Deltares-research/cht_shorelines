import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from cht_shorelines import Shorelines


@pytest.mark.parametrize("kind", ["basemap", "forcing"])
def test_plot_title_and_optional_export(kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = Shorelines(tmp_path)
    model.grid.set_coastline(np.array([[0, 0], [1, 1]]))
    plot = model.plot_basemap if kind == "basemap" else model.plot_forcing
    fig, _ = plot(title="Inspect only")
    plt.close(fig)
    assert not list(tmp_path.iterdir())
    output = tmp_path / "plot.svg"
    fig, _ = plot(title="Sand Motor preview", savepath=output)
    try:
        assert "Sand Motor preview" in output.read_text(encoding="utf-8")
    finally:
        plt.close(fig)


def test_basemap_with_local_background(tmp_path):
    pytest.importorskip("contextily")
    import rasterio
    from rasterio.transform import from_origin

    model = Shorelines(tmp_path, crs=28992)
    coast = np.array([[10, 10], [14, 14], [np.nan, np.nan], [18, 19], [19, 20]])
    model.grid.set_coastline(coast)
    raster = tmp_path / "background.tif"
    with rasterio.open(raster, "w", driver="GTiff", width=30, height=30, count=3,
                       dtype="uint8", crs=model.crs, transform=from_origin(0, 30, 1, 1)) as ds:
        ds.write(np.full((3, 30, 30), 120, dtype=np.uint8))
    fig, ax = model.plot_basemap(bmap=raster)
    try:
        assert len(ax.images) == 1
        np.testing.assert_equal(ax.lines[0].get_xydata(), coast)
        assert ax.get_xlim()[0] < 10 and ax.get_xlim()[1] > 19
    finally:
        plt.close(fig)


@pytest.mark.parametrize("geoms, forcing", [(True, False), (False, True), (False, False)])
def test_basemap_layers_toggle_independently(tmp_path, geoms, forcing):
    model = Shorelines(tmp_path)
    coords = np.array([[0, 0], [1, 1]])
    model.grid.set_coastline(coords)
    model.structures.set_structures(coords + 1)
    model.structures.set_revetments(coords + 2)
    model.wave_boundary_conditions.spatial_wave_points = [{"x": 10, "y": 20}]
    fig, ax = model.plot_basemap(plot_geoms=geoms, plot_forcing=forcing)
    try:
        labels = ax.get_legend_handles_labels()[1]
        assert "Initial coastline" in labels
        assert ("Hard structures" in labels) == geoms
        assert ("Revetments" in labels) == geoms
        assert ("Wave stations" in labels) == forcing
        if forcing:
            np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[10, 20]])
    finally:
        plt.close(fig)


def test_wave_plots_use_weights_or_times_as_appropriate(tmp_path):
    model = Shorelines(tmp_path)
    waves = model.wave_boundary_conditions
    waves.set_wave_climate(pd.DataFrame({"hs": [2, 1], "tp": [6, 8],
                                         "dir": [359, 360], "prob": [3, 1]}))
    fig, (rose, heights) = model.plot_forcing()
    try:
        bars = [p.get_height() for p in rose.patches]
        np.testing.assert_allclose([bars[0], bars[-1], sum(bars)], [25, 75, 100])
        np.testing.assert_allclose(heights.collections[0].get_offsets(), [[359, 2], [0, 1]])
    finally:
        plt.close(fig)
    waves.set_timeseries(pd.DataFrame({"time": pd.date_range("2020", periods=2),
                                       "hs": [1, 2], "tp": [5, 6], "dir": [359, 1]}))
    fig, axes = model.plot_forcing()
    try:
        np.testing.assert_array_equal(axes[2].lines[0].get_ydata(), [359, 1])
        assert axes[2].lines[0].get_linestyle() == "None"
    finally:
        plt.close(fig)
