.. _light:

=====
light
=====

.. autofunction:: k3d.factory.light

.. seealso::
    - :ref:`mesh`
    - :ref:`glb` - lights in a glTF file are read as these

--------
Examples
--------

A spot on a sphere
^^^^^^^^^^^^^^^^^^

A warm spot light from the upper right. The ``lighting`` of the plot is turned down, so the spot
is what lights the scene; in the ``cinematic`` renderer it also casts the sphere's shadow.

.. code-block:: python3

    import numpy as np
    import k3d

    floor = k3d.mesh([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], [[0, 1, 2], [0, 2, 3]],
                     color=0xcccccc, roughness=0.8)
    ball = k3d.points([[0, 0, 0.6]], point_size=1.2, shader='mesh', color=0xe04040)

    spot = k3d.light('spot', position=[1.5, -1.0, 2.5], target=[0, 0, 0.3],
                     intensity=30, angle=25, penumbra=0.3, color=0xffd9a0)

    plot = k3d.plot(lighting=0.3, grid_visible=False)
    plot += floor
    plot += ball
    plot += spot
    plot.display()

.. k3d_plot ::
  :filename: plots/factory/light_spot_plot.py

Lights change like any other parameter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python3

    spot.color = 0x80b0ff
    spot.intensity = 60
    spot.position = [-2, -1, 2]

Every parameter but ``circular`` and ``visible_to_camera`` can also be a time series, so a light
can move or fade with ``plot.time``.
