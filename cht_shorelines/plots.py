from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from .shorelines import Shorelines


def plot_basemap(
    model: Shorelines, bmap: str | Path | None = None, *, ax: Axes | None = None,
    plot_geoms: bool = True, plot_forcing: bool = True,
    title: str | None = None, savepath: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Draw case geometry with an optional background in the model CRS.

    Parameters
    ----------
    model : Shorelines
        Case with an initial coastline.
    bmap : str or pathlib.Path, optional
        Tile provider name or georeferenced raster path. Omit for no background.
    ax : matplotlib.axes.Axes, optional
        Existing axes; new axes are created if omitted.
    plot_geoms : bool, optional
        Draw hard structures and revetments. The initial coastline is always drawn.
    plot_forcing : bool, optional
        Draw markers for wave stations with spatial coordinates.
    title : str, optional
        Map title. Defaults to the model CRS title; use an empty string for none.
    savepath : str or pathlib.Path, optional
        Output image path. If omitted, no file is written.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the map.
    ax : matplotlib.axes.Axes
        Axes containing the case layers.
    """
    coast = model.grid.coastline
    if coast is None or not len(coast):
        raise ValueError("Set or read a coastline before plotting the model.")
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    ax.plot(coast[:, 0], coast[:, 1], label="Initial coastline", color="#007f83", linewidth=2)
    if plot_geoms:
        for coords, label, color in (
            (model.structures.structures, "Hard structures", "#923657"),
            (model.structures.revetments, "Revetments", "#b2521a"),
        ):
            if coords is not None and len(coords):
                ax.plot(coords[:, 0], coords[:, 1], label=label, color=color, linewidth=2)
    points = model.wave_boundary_conditions.spatial_wave_points
    if plot_forcing and points:
        ax.scatter([p["x"] for p in points], [p["y"] for p in points],
                   marker="^", color="#604491", edgecolors="white", s=65,
                   label="Wave stations", zorder=3)
    if bmap is not None:
        try:
            import contextily as cx
        except ModuleNotFoundError as exc:
            if exc.name != "contextily":
                raise
            raise ImportError("Install contextily or cht_shorelines[examples] for map backgrounds.") from exc
        cx.add_basemap(ax, source=str(bmap), crs=model.crs, zorder=0)
    if model.crs.is_geographic:
        ax.set(xlabel="Longitude (degrees)", ylabel="Latitude (degrees)")
    else:
        unit = model.crs.axis_info[0].unit_name
        ax.set(xlabel=f"Easting ({unit})", ylabel=f"Northing ({unit})")
    ax.set(aspect="equal", title=f"ShorelineS setup | {model.crs.name}" if title is None else title)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.legend()
    if savepath is not None:
        ax.figure.savefig(savepath, dpi=160, bbox_inches="tight")
    return ax.figure, ax


def plot_forcing(
    model: Shorelines, *, title: str | None = None, savepath: str | Path | None = None,
) -> tuple[Figure, list[Axes]]:
    """Plot wave climates, time series or the constant reference condition.

    Parameters
    ----------
    model : Shorelines
        Case supplying the wave boundary conditions.
    title : str, optional
        Overall figure title, in addition to the panel labels.
    savepath : str or pathlib.Path, optional
        Output image path. If omitted, no file is written.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the prescribed wave conditions.
    axes : list of matplotlib.axes.Axes
        Panels in display order.
    """
    fig, axes = _plot_wave_conditions(model)
    if title is not None:
        fig.suptitle(title)
    if savepath is not None:
        fig.savefig(savepath, dpi=160, bbox_inches="tight")
    return fig, axes


def _plot_wave_conditions(model: Shorelines) -> tuple[Figure, list[Axes]]:
    waves = model.wave_boundary_conditions
    climates = dict(waves.station_climates)
    if waves.wave_climate is not None:
        climates[waves.wave_climate_file or "Wave climate"] = waves.wave_climate
    if climates and waves.wave_timeseries:
        raise ValueError("Cannot compare climate tables and time series on the same wave plot.")
    if climates:
        fig = plt.figure(figsize=(11, 5), layout="constrained")
        rose = fig.add_subplot(121, projection="polar")
        heights = fig.add_subplot(122)
        edges = np.arange(0, 361, 30)
        for i, (name, table) in enumerate(climates.items()):
            directions = table["dir"].to_numpy() % 360
            weights = table["prob"].to_numpy() if "prob" in table else np.ones(len(table))
            if not np.all(np.isfinite(weights)) or np.any(weights < 0) or not weights.sum() > 0:
                raise ValueError(f"{name}: wave climate weights must be finite, nonnegative and total more than zero.")
            if not np.all(np.isfinite(directions)):
                raise ValueError(f"{name}: nonfinite wave direction.")
            frequency, _ = np.histogram(directions, bins=edges, weights=100 * weights / weights.sum())
            width = 25 / len(climates)
            centers = edges[:-1] + 15 + (i - (len(climates) - 1) / 2) * width
            color = f"C{i % 10}"
            rose.bar(np.deg2rad(centers), frequency, width=np.deg2rad(width), color=color)
            heights.scatter(directions, table["hs"], s=20, alpha=.7, color=color, label=name)
        rose.set_theta_zero_location("N")
        rose.set_theta_direction(-1)
        rose.set_thetagrids(range(0, 360, 45), ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
        rose.yaxis.set_major_formatter("{x:g}%")
        rose.set_title("Relative frequency per 30-degree sector", pad=18)
        heights.set(xlabel="Wave direction (degrees)", ylabel="Significant wave height (m)",
                    xlim=(0, 360), title="Prescribed wave conditions")
        heights.legend(fontsize="small")
        return fig, [rose, heights]

    if waves.wave_timeseries:
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 6), layout="constrained")
        for name, table in waves.wave_timeseries.items():
            for ax, col, label in zip(axes, ("hs", "tp", "dir"), ("Hs (m)", "Tp (s)", "Direction (deg)")):
                ax.plot(table["time"], table[col], label=name,
                        linestyle="none" if col == "dir" else "-", marker=".")
                ax.set_ylabel(label)
        axes[0].set_title("Wave forcing time series")
        axes[0].legend()
        axes[-1].set_xlabel("Time")
        return fig, list(axes)

    v = model.input.variables
    if v.wvcfile or v.waveclimfile:
        raise ValueError(f"No wave data loaded for {v.wvcfile or v.waveclimfile}.")
    fig, ax = plt.subplots(layout="constrained")
    ax.scatter([v.phiw0], [v.hso], s=80)
    ax.set(xlabel="Reference wave direction (degrees)", ylabel="Significant wave height (m)",
           title=f"Constant wave input | period {v.tper:g} s, spread {v.spread:g} degrees")
    return fig, [ax]
