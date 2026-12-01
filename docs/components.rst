Anatomy of a ShorelineS model
=============================

A ``Shorelines`` instance owns the case CRS (``model.crs``, a ``pyproj.CRS``)
and eleven components. **None has a generic** ``.data`` **attribute.** Each
component exposes named fields for the different things it manages. The
schematic groups them by purpose; all are direct attributes of the model.

::

   Shorelines
   |
   +-- Case configuration
   |   `-- input                     runfile settings and file references
   +-- Geometry and interventions
   |   |-- grid                      initial coastline, not a raster grid
   |   |-- initial_conditions        dune foot and other initial features
   |   |-- structures                hard/permeable structures and revetments
   |   `-- nourishments              scheduled sediment placements
   +-- Processes and forcing
   |   |-- wave_boundary_conditions  offshore forcing and station locations
   |   |-- dunes                     dune evolution using initial dune geometry
   |   |-- tide                      tide forcing and profile
   |   |-- runup                     wave/water inputs and runup locations
   |   `-- climate_change            changes in sea level and waves
   `-- Results
       `-- output                    placeholder, no result data yet

What is stored in Python?
-------------------------

The fields below are relative to the named component. An optional field may
be ``None`` or an empty collection until the case is configured or read.

.. list-table::
   :header-rows: 1

   * - Component
     - Representative fields and data types
   * - ``input``
     - ``variables`` is a settings object with named scalars, strings and
       lists (including file references). ``root`` is the case directory.
   * - ``grid``
     - ``coastline`` is a NumPy array of XY vertices, with NaN rows between
       sections. ``extra_xy_files`` is a dictionary of additional XY inputs.
   * - ``initial_conditions``
     - NumPy coordinate arrays and numeric tables: ``dunes`` (dune-foot
       geometry and properties), ``channel``, ``spit_polygon``, ``flood_delta``,
       ``sediment_limiter``, ``river_discharges`` and ``mangroves``.
   * - ``structures``
     - ``structures``, ``permeable`` and ``revetments`` are XY arrays;
       ``transmission_characteristics`` is a numeric table.
   * - ``nourishments``
     - ``nourishments`` is a pandas DataFrame with start/end coordinates,
       dates and volume. ``shoreface_nourishments`` is a numeric array.
   * - ``wave_boundary_conditions``
     - ``wave_climate`` is a DataFrame; ``station_climates`` and
       ``wave_timeseries`` map filenames to DataFrames. ``spatial_wave_points``
       is a list of records with XY, filename, height factor and direction
       offset. Wind and water-level inputs also have named fields.
   * - ``dunes``
     - Parameters such as ``cs`` refer back to ``input.variables``. Wind and
       water-level forcing use DataFrames, station dictionaries and point
       lists. Dune geometry belongs to ``initial_conditions``, not a second copy.
   * - ``tide``
     - ``tide_data`` and ``tide_profile`` hold numeric arrays. Water-level
       forcing can also use a DataFrame or station tables and point records.
   * - ``runup``
     - ``water_levels`` and ``wave_conditions`` hold forcing tables, with
       station-specific variants. ``water_locations`` and ``wave_locations``
       are numeric arrays. This component writes location files, not forcing files.
   * - ``climate_change``
     - ``sea_level_rise``, ``wave_height_change`` and ``wave_direction_change``
       represent scalar changes or time/value series.
   * - ``output``
     - Empty component; it does not currently load or store solver results.

For the GeoPandas discussion, wave forcing illustrates the distinction:
``model.wave_boundary_conditions.spatial_wave_points`` describes **where**,
while ``station_climates`` holds **what is prescribed** there. Only the former
needs a spatial geometry. See the `geometry design discussion <geometry_representation.rst>`_.
