.. _plot:

====
plot
====

.. autofunction:: k3d.factory.plot

----------
Parameters
----------

The factory forwards everything it is given to the :class:`~k3d.plot.Plot`
widget, whose traits are the parameters:

.. autoclass:: k3d.plot.Plot

-------
Methods
-------

Display
^^^^^^^

.. automethod:: k3d.plot.Plot.display

.. automethod:: k3d.plot.Plot.render

.. automethod:: k3d.plot.Plot.close

Camera
^^^^^^

.. automethod:: k3d.plot.Plot.camera_reset

.. automethod:: k3d.plot.Plot.get_auto_camera

.. automethod:: k3d.plot.Plot.get_auto_grid

Time
^^^^

.. automethod:: k3d.plot.Plot.start_auto_play

.. automethod:: k3d.plot.Plot.stop_auto_play

.. automethod:: k3d.plot.Plot.next_frame

.. automethod:: k3d.plot.Plot.previous_frame

.. automethod:: k3d.plot.Plot.step_frame

.. automethod:: k3d.plot.Plot.get_time_series_range

.. automethod:: k3d.plot.Plot.get_time_series_times

Screenshots
^^^^^^^^^^^

.. automethod:: k3d.plot.Plot.fetch_screenshot

.. automethod:: k3d.plot.Plot.yield_screenshots

Snapshots
^^^^^^^^^

.. automethod:: k3d.plot.Plot.fetch_snapshot

.. automethod:: k3d.plot.Plot.yield_snapshots

.. automethod:: k3d.plot.Plot.get_snapshot

.. automethod:: k3d.plot.Plot.get_binary_snapshot

.. automethod:: k3d.plot.Plot.load_binary_snapshot

.. automethod:: k3d.plot.Plot.get_binary_snapshot_objects

.. automethod:: k3d.plot.Plot.get_plot_params

.. automethod:: k3d.plot.Plot.set_plot_params

.. automethod:: k3d.plot.Plot.get_static_path

glTF
^^^^

.. automethod:: k3d.plot.Plot.fetch_gltf

.. automethod:: k3d.plot.Plot.yield_gltfs

--------
Examples
--------

Coloring
^^^^^^^^

.. code-block:: python3

    import k3d

    plot = k3d.plot(background_color=0x1e1e1e,
                    grid_color=0xd2d2d2,
                    label_color=0xf0f0f0)

    plot.display()

.. k3d_plot ::
  :filename: plots/factory/plot_coloring_plot.py

Axes and bounds
^^^^^^^^^^^^^^^

.. code-block:: python3

    import k3d

    plot = k3d.plot(grid=(0, 0, 0, 60, 20, 50),
                    axes=['Time', 'Mass', 'Temperature'])

    plot.display()

.. k3d_plot ::
  :filename: plots/factory/plot_axes_and_bounds_plot.py

Static
^^^^^^

.. code-block:: python3

    import k3d

    plot = k3d.plot(camera_no_pan=True,
                    camera_no_rotate=True,
                    camera_no_zoom=True,
                    menu_visibility=False)

    plot.display()

.. k3d_plot ::
  :filename: plots/factory/plot_static_plot.py