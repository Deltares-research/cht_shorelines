from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pyproj import CRS

from .climate_change import ShorelinesClimateChange
from .dunes import ShorelinesDunes
from .grid import ShorelinesDomain
from .initial_conditions import ShorelinesInitialConditions
from .input import ShorelinesInput
from .io import PathLike, normalize_optional_file_name
from .nourishments import ShorelinesNourishments
from .output import ShorelinesOutput
from .runup import ShorelinesRunup
from .structures import ShorelinesStructures
from .tide import ShorelinesTide
from .wave_boundary_conditions import ShorelinesWaveBoundaryConditions

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class Shorelines:
    """Create an in-memory ShorelineS case or load an existing one.

    Parameters
    ----------
    root : str or pathlib.Path, optional
        Case directory. Defaults to the current working directory.
    crs : int, str or pyproj.CRS, optional
        Model coordinate reference system. Defaults to EPSG:3395. An EPSG
        code in the runfile takes precedence when reading a case.
    mode : {"r", "w"}, optional
        ``"w"`` (default) initializes model defaults without reading or
        writing files. ``"r"`` also reads the case during initialization.
        Neither mode prevents a subsequent explicit write.
    runfile : str or pathlib.Path, optional
        Runfile name. Defaults to the case directory name followed by ``.txt``.
    """

    def __init__(
        self,
        root: PathLike | None = None,
        crs: int | str | CRS = 3395,
        mode: Literal["r", "w"] = "w",
        runfile: PathLike | None = None,
    ) -> None:
        if not root:
            root = os.getcwd()
        if mode not in {"r", "w"}:
            raise ValueError("mode must be 'r' or 'w'")

        self.function_path = r"D:\oss\shorelinestki\trunk\functions"
        self.input = ShorelinesInput(
            root, runfile=normalize_optional_file_name(runfile, argument="runfile")
        )
        self.crs = CRS.from_user_input(crs)
        self.grid = ShorelinesDomain(self)
        self.initial_conditions = ShorelinesInitialConditions(self)
        self.dunes = ShorelinesDunes(self)
        self.wave_boundary_conditions = ShorelinesWaveBoundaryConditions(self)
        self.structures = ShorelinesStructures(self)
        self.nourishments = ShorelinesNourishments(self)
        self.tide = ShorelinesTide(self)
        self.runup = ShorelinesRunup(self)
        self.climate_change = ShorelinesClimateChange(self)
        self.output = ShorelinesOutput()

        if mode == "r":
            self.read()

    @property
    def path(self) -> str:
        """Shared directory for the runfile and component attribute files."""
        return str(self.input.root)

    @path.setter
    def path(self, value: PathLike) -> None:
        self.input.root = Path(value)

    def read(self) -> None:
        """Read the runfile, its EPSG code if present, and supported attribute files.

        Notes
        -----
        Reading updates the current instance; it does not reset all components
        or omitted settings. Open a new instance for a clean load.
        """
        self.input.read()
        if getattr(self.input.variables, "epsg", None) is not None:
            self.crs = CRS.from_epsg(self.input.variables.epsg)
        self.read_attribute_files()

    def write(self) -> None:
        """Write case files under ``path``, recording the CRS if it has an EPSG code."""
        Path(self.path).mkdir(parents=True, exist_ok=True)
        epsg = self.crs.to_epsg()
        if epsg is not None:
            self.input.variables.epsg = epsg
        elif hasattr(self.input.variables, "epsg"):
            del self.input.variables.epsg
        self.write_attribute_files()
        self.input.write()

    def read_attribute_files(self) -> None:
        """
        Read all supported attribute files referenced by the runfile.
        """
        self.grid.read()

        self.initial_conditions.read()
        self.dunes.read()

        self.wave_boundary_conditions.read()

        self.structures.read()

        self.nourishments.read()

        self.tide.read()

        self.runup.read()

        self.climate_change.read()

    def write_attribute_files(self) -> None:
        """Write supported component files without writing the runfile."""
        self.grid.write()

        self.wave_boundary_conditions.write()
        self.structures.write()
        self.initial_conditions.write()
        self.dunes.write()
        self.nourishments.write()
        self.tide.write()
        self.runup.write()
        self.climate_change.write()

    def write_matlab_runner(
        self,
        name: PathLike | None = None,
        shoreline_functions_path: PathLike | None = None,
    ) -> Path:
        """Write a MATLAB launch script without running the case.

        Parameters
        ----------
        name : str or pathlib.Path, optional
            Script name. Defaults to ``run_<runfile stem>.m``.
        shoreline_functions_path : str or pathlib.Path, optional
            Directory of ShorelineS MATLAB functions. Defaults to ``function_path``.

        Returns
        -------
        pathlib.Path
            Path to the generated script.
        """
        if shoreline_functions_path is None:
            shoreline_functions_path = self.function_path
        if name is None:
            name = f"run_{Path(self.input.runfile_name).stem}.m"
        else:
            name = normalize_optional_file_name(name, argument="name")
        path = Path(self.path) / name
        runfile = self.input.runfile_name.replace("\\", "/")
        functions_path = str(shoreline_functions_path).replace("'", "''")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(
                [
                    f"addpath(genpath('{functions_path}'));",
                    f"runShorelineS('{runfile}');",
                    "",
                ]
            ),
            encoding="utf-8",
            newline="\n",
        )
        return path

    def clear_spatial_attributes(self) -> None:
        """Reinitialize spatial components without resetting runfile variables."""
        self.grid = ShorelinesDomain(self)
        self.wave_boundary_conditions = ShorelinesWaveBoundaryConditions(self)
        self.structures = ShorelinesStructures(self)
        self.initial_conditions = ShorelinesInitialConditions(self)
        self.dunes = ShorelinesDunes(self)
        self.nourishments = ShorelinesNourishments(self)
        self.tide = ShorelinesTide(self)
        self.runup = ShorelinesRunup(self)
        self.climate_change = ShorelinesClimateChange(self)

    def check_times(self) -> tuple[bool, list[str]]:
        """
        Check whether forcing time series cover the simulation period.

        Returns
        -------
        tuple of bool and list of str
            Boolean success flag and validation messages for uncovered periods.
        """
        # Check that the boundary and other forcing fully covers the simulation time
        messages = []
        okay = True

        # Boundary conditions
        ok, message = self.wave_boundary_conditions.check_times()
        if not ok:
            okay = False
            messages.extend(message)

        ok, message = self.dunes.check_times()
        if not ok:
            okay = False
            messages.extend(message)

        return okay, messages

    def plot_basemap(
        self, bmap: str | Path | None = None, *, ax: Axes | None = None,
        plot_geoms: bool = True, plot_forcing: bool = True,
        title: str | None = None, savepath: str | Path | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot the coastline, structures, revetments and wave stations in the model CRS.

        Parameters
        ----------
        bmap : str or pathlib.Path, optional
            Online tile provider name (e.g. ``"OpenStreetMap.Mapnik"``) or path
            to a georeferenced raster. Both require Contextily.
            By default no background is drawn and no network access is needed.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. By default a new figure and axes are created.
        plot_geoms : bool, optional
            Draw hard structures and revetments. The coastline remains visible.
        plot_forcing : bool, optional
            Draw spatial wave station locations, not their forcing values.
        title : str, optional
            Override the default map title. Use an empty string for no title.
        savepath : str or pathlib.Path, optional
            Output image path. If omitted, no file is written.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the map.
        ax : matplotlib.axes.Axes
            Map axes in model coordinates.
        """
        from .plots import plot_basemap

        return plot_basemap(
            self, bmap=bmap, ax=ax, plot_geoms=plot_geoms, plot_forcing=plot_forcing,
            title=title, savepath=savepath,
        )

    def plot_forcing(
        self, *, title: str | None = None, savepath: str | Path | None = None,
    ) -> tuple[Figure, list[Axes]]:
        """Plot prescribed wave forcing, not simulation results.

        Parameters
        ----------
        title : str, optional
            Overall figure title, in addition to the panel labels.
        savepath : str or pathlib.Path, optional
            Output image path. If omitted, no file is written.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the wave forcing plots.
        axes : list of matplotlib.axes.Axes
            Directional frequency and wave height for climates; height, period
            and direction for time series; or one panel for constant waves.
        """
        from .plots import plot_forcing

        return plot_forcing(self, title=title, savepath=savepath)
