Should ShorelineS store its geometry in GeoPandas?
=================================================

Discussion note, not a decision. The question is not whether to accept a
GeoDataFrame from a notebook. It is which object owns the geometry after
import: when a user edits a shoreline, what does the model update and write?

The Sand Motor example illustrates the choice. Its survey has two ordered
shoreline sections in EPSG:28992. The notebook represents them as two line
features with a CRS; the backend holds XY coordinates with a NaN break and
keeps the CRS on the model. Both representations describe the same coast.
Joining the two lines, reversing one, or assigning the wrong CRS does not.

Who owns a value, and how does it reach disk?
---------------------------------------------

The `component overview <components.rst>`_ lists today's named fields.
There is no uniform ``component.data``. Nor is the component a user calls
necessarily the one that stores the value. For example,
``model.dunes.set_dunes(rows)`` enables dune evolution and sets the starting
geometry in ``model.initial_conditions.dunes``. ``model.dunes.geometry``
exposes that same table; ``model.dunes.cs`` instead refers to an erosion
parameter in ``model.input.variables``. Geometry and parameters have
different owners and are written to different files.

The coastline gives a simpler example of the current lifecycle:

.. code-block:: python

   from cht_shorelines import Shorelines

   model = Shorelines("example_case", crs=28992, runfile="case.txt")
   model.grid.set_coastline([[71000, 451000], [71100, 451050]])
   model.write()
   saved = Shorelines("example_case", mode="r", runfile="case.txt")
   coastline = saved.grid.coastline

Construction starts with in-memory defaults. The setter assigns the XY data
to ``grid.coastline`` and the filename to ``input.variables.ldbcoastline``.
The model writes component files first, then the runfile that refers to them.
Opening a fresh instance reverses that sequence: read the runfile, restore the
CRS if an EPSG code is present, then load the referenced component data.

Two viable designs
------------------

* **Keep arrays internally; convert at the API boundary.** Accept and return
  GeoDataFrames through shared converters rather than repeating conversions in
  notebooks and Dashboard. Existing array consumers and ShorelineS file writers
  change little. The trade-off is that an exported GeoDataFrame is a snapshot:
  editing it does not edit the model until it is passed back. Feature attributes
  also need an explicit home if the model is to retain them.
* **Make GeoDataFrames the internal source of truth for spatial features.**
  Store one row per shoreline section, for example, with its geometry and CRS.
  Users could inspect, select, reproject and export features with familiar GIS
  tools. Derive XY arrays when writing ShorelineS files or performing numerical
  work. This would make GeoPandas a core dependency and require a migration
  path for callers that currently read or modify arrays. It would not require
  turning wave-climate or time-series tables into geometry: a station point
  identifies *where*; its linked pandas table describes *what happens there*.

Questions to settle together
----------------------------

1. Should editing a returned GeoDataFrame change the model, or should edits
   be applied through a setter? Avoid two independently editable copies.
2. Is the model CRS authoritative? What should happen on import if the feature
   CRS is missing or different? Assigning a CRS label is not reprojection.
3. What must survive a save and reopen? Section boundaries, vertex order and
   coordinates are essential. A GIS feature ID or survey date may be useful
   in Python but cannot be assumed to survive an XY-only file format.
4. For each distinct input, can we name its public creation/edit method,
   its single in-memory owner, any components that use it, and the file or
   runfile field from which it is restored? Would a common ``.data`` make
   those relationships clearer, or hide the difference between, for example,
   wave station locations and the forcing tables they reference?

A small way to decide
---------------------

Try both designs on the same coastline before migrating other components.
Load the two Sand Motor sections, edit one vertex, write the case and reopen
it in a fresh model. Check the CRS, section count, vertex order and coordinates
to file precision, and verify that the existing NumPy input still works.
Compare how much conversion code the notebook, Dashboard and writer each need.
If both approaches produce the same files, choose based on which makes the
intended editing workflow clearer, not just which removes the most conversions.
