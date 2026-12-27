.. _utilities:

=========
Utilities
=========

Names exported from the top-level ``k3d`` package that are neither a plot object, a colormap
nor a helper.

------------------------
transfer_function_editor
------------------------

.. autofunction:: k3d.transfer_function_editor

The editor is a widget of its own. Linked to a volume, it drives the volume's colours and
opacities as you drag the points:

.. code-block:: python3

    import k3d
    import numpy as np
    import ipywidgets as widgets

    x, y, z = np.mgrid[-1:1:64j, -1:1:64j, -1:1:64j]
    volume = k3d.volume(np.exp(-4 * (x ** 2 + y ** 2 + z ** 2)).astype(np.float32))
    tf_editor = k3d.transfer_function_editor()

    plot = k3d.plot()
    plot += volume
    tf_editor.display()
    plot.display()

    widgets.jslink((tf_editor, 'color_map'), (volume, 'color_map'))
    widgets.jslink((tf_editor, 'opacity_function'), (volume, 'opacity_function'))

``examples/transfer_function.ipynb`` does the same on a CT scan, with a colormap picker.

------------------------------
clone_object and create_object
------------------------------

.. autofunction:: k3d.clone_object

.. autofunction:: k3d.create_object

``create_object`` reads the dictionaries a binary snapshot is made of - it is what
:meth:`~k3d.plot.Plot.load_binary_snapshot` calls for every object it finds.

-------
Colours
-------

``k3d.nice_colors`` is a tuple of 22 colours that stay apart from one another, as packed hex
ints - handy for telling a handful of objects apart:

.. code-block:: python3

    for i, cloud in enumerate(clouds):
        plot += k3d.points(cloud, color=k3d.nice_colors[i % len(k3d.nice_colors)])

``k3d.default_colormap`` is the colormap a factory takes when ``color_map`` is not given:
``k3d.matplotlib_color_maps.Inferno``.

--------
Protocol
--------

.. autofunction:: k3d.switch_to_binary_protocol

.. autofunction:: k3d.switch_to_text_protocol
