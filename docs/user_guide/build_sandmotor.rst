Building the Sand Motor from Python
==================================

Open the `step-by-step notebook <../../examples/1_build_sandmotor.ipynb>`_.
From the package checkout, run ``python -m pip install -e ".[examples]"``
and select that environment as the notebook kernel. The example uses the local ShorelineS testbed data;
the data and reference results are not bundled in the package.

1. Point ``data`` at ``Sandmotor_STmerge/data``. For a build without plots,
   run steps 1–5 in order and skip every cell labelled **Optional**.
2. Load the two surveyed coastline sections in EPSG:28992 as the initial geometry.
3. Configure the VR14 transport parameters and the five spatial coast angles.
4. Import ``sandmotor.wvc``. The three referenced station climates are stored
   as pandas tables. A missing station prevents import.
5. Write the new case. Each run writes to the same
   ``generated_models/Sandmotor_STmerge`` folder under the notebook's working
   directory. Rerunning replaces the generated inputs, so use a separate case
   folder for manual edits you want to keep. The SVN data is never modified.
6. Reopen the case to check station coordinates, table values, geometry and
   merge settings. Optionally map the model setup first, then plot its wave climates.

The ``generated_models/`` directory is ignored by Git.

To inspect the result interactively, select ShorelineS in DelftDashboard and
use **File > Open** on the printed ``sandmotor.txt``. To create the forcing
there instead, use **Waves > Load station index**. The GUI calls the same
backend import method as the notebook.

Map the saved setup
-------------------

Call ``saved.plot_basemap()`` to inspect the initial coastline, hard structures,
revetments and wave stations without network access. Use ``plot_geoms=False``
to hide the structures and revetments, or ``plot_forcing=False`` to hide the
wave station markers. The initial coastline remains visible. Constant waves
without station coordinates have no marker. To add a background,
install Contextily (already included in the ``examples`` extra).
Pass ``bmap="nlmaps.pastel"`` for Dutch PDOK tiles, as in the notebook,
or a georeferenced GeoTIFF path for offline imagery covering the case. The
background is reprojected to the model CRS. Use online tiles only for
georeferenced models: the provider receives requests for the plotted area.
Both plot methods accept ``title`` and ``savepath``. The notebook passes
``savepath=case / "setup_map.png"`` for the map and omits it for the wave
plot. Without a save path, no image is written.

Inspect wave forcing
--------------------

``fig, axes = saved.plot_forcing()`` displays the configured wave inputs
without running a simulation. Climate tables show directional frequency
(weights normalized per station; equal weights if no probability column)
and significant wave height versus direction. Time series instead show Hs,
Tp and direction over time; directions are points rather than lines across
the 360-degree wrap. With constant waves, the reference condition is marked
and its period and spread are reported. These are prescribed offshore
conditions, not model results. Wind and water levels are not plotted.
