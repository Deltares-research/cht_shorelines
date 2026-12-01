cht_shorelines
==============

Model creation
--------------

Start with `Building the Sand Motor from Python <user_guide/build_sandmotor.rst>`_.
The example creates a case directory that can be reopened in Python or
DelftDashboard. Neither MATLAB nor DelftDashboard is needed to write the inputs.

See `Anatomy of a ShorelineS model <components.rst>`_ for a component diagram
and a guide to the data each component holds.

Design discussion
-----------------

`Should ShorelineS store its geometry in GeoPandas? <geometry_representation.rst>`_
compares internal storage with conversion at the Python API boundary. No
migration has been decided.
