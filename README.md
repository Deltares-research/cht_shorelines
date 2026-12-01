# cht_shorelines

Build, write and inspect ShorelineS model inputs from Python.

## Installation

From the package checkout, install the backend in editable mode:

```shell
python -m pip install -e .
```

To run the [Sand Motor notebook](examples/1_build_sandmotor.ipynb), install the
`examples` extra instead and select that environment as the notebook kernel:

```shell
python -m pip install -e ".[examples]"
```

The extra adds GeoPandas and Shapely for survey geometry, IPykernel for
notebook execution, and Contextily for optional background maps. The example
uses local survey and wave climate files that are not bundled with the package;
see the [Sand Motor guide](docs/user_guide/build_sandmotor.rst).

## How geometry is represented

The backend accepts coastline sections as NumPy arrays of `(x, y)` coordinates
and keeps the coordinate reference system on the model. GeoPandas and Shapely
are not required to write or reopen a case. The notebook uses a GeoDataFrame to
keep each survey line with its CRS, then passes its coordinates to the backend.
DelftDashboard also uses GeoDataFrames for editable map layers.
