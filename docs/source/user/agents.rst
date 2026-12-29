.. _agents:

==================
K3D for AI agents
==================

One page for a language model or a coding agent that is about to write K3D code. It lists
what differs from matplotlib, plotly and pyvista, and what to do where there is no notebook.
The same text is served as Markdown at https://k3d-jupyter.org/user/agents.md, the index of the
whole documentation at https://k3d-jupyter.org/llms.txt, and everything in one file at
https://k3d-jupyter.org/llms-full.txt.

----------------
The whole model
----------------

.. code-block:: python3

    import k3d
    import numpy as np

    plot = k3d.plot()                      # the canvas
    plot += k3d.points(np.random.rand(1000, 3), point_size=0.02, color=0x3f6bc5)
    plot += k3d.line([[0, 0, 0], [1, 1, 1]], width=0.01)
    plot                                   # last expression of a notebook cell, or plot.display()

- A plot is made with ``k3d.plot()``, objects with factory functions (``k3d.points``,
  ``k3d.mesh``, ``k3d.line``, ``k3d.vectors``, ``k3d.volume``, ``k3d.voxels``,
  ``k3d.marching_cubes``, ``k3d.surface``, ``k3d.text``, ``k3d.label``...), and an object joins
  a plot with ``plot += obj``. ``plot -= obj`` removes it.
- ``plot += a + b`` adds two objects. ``plot += [a, b]`` raises ``TypeError``.
- There is no ``show()``, no ``figure``, no ``subplots``, no ``title``. A second plot is a
  second ``k3d.plot()``.
- Objects are live: ``obj.positions = new_array``, ``obj.color = 0xff0000``,
  ``plot.camera = [...]`` update a displayed plot at once. Do not build a new plot to change one.

-------------------------------
Where there is no notebook
-------------------------------

``plot.display()`` draws only in Jupyter (JupyterLab, Notebook, Colab, VS Code). In a script,
a terminal or CI it shows nothing. Write a file instead.

**An interactive HTML file.** Needs no browser and no extra package:

.. code-block:: python3

    plot.save_html('plot.html')

The file holds the viewer and the data and opens offline. See :ref:`snapshots`.

**A PNG.** Needs ``pip install "k3d[headless]"`` and Chrome or Chromium on the machine:

.. code-block:: python3

    plot.save_png('plot.png', width=1280, height=720)

It starts a headless browser, renders in software, takes the picture and closes the browser.
The image is ``width * screenshot_scale`` wide, and ``screenshot_scale`` is 2 unless
``k3d.plot(screenshot_scale=1)``. Look at the PNG before you answer: it is the only way to
know what the plot shows.

Both methods are new in 3.4.2. On an older K3D, and for many frames from one browser, write
the same by hand:

.. code-block:: python3

    with open('plot.html', 'w', encoding='utf-8') as f:
        f.write(plot.get_snapshot())

    from k3d.headless import k3d_remote, get_headless_driver

    headless = k3d_remote(plot, get_headless_driver(), width=1280, height=720, port=0)

    try:
        headless.sync(hold_until_refreshed=True)

        with open('plot.png', 'wb') as f:
            f.write(headless.get_screenshot())
    finally:
        headless.close()

``port=0`` takes a free port; the default 8080 is often taken. Always ``close()``, or a
browser stays running. See :ref:`headless`.

In a notebook ``plot.fetch_screenshot()`` only asks for the image: ``plot.screenshot``
(base64) is filled after the cell has finished, not on the next line.

------------------------------------------------
Arguments that are not what other libraries take
------------------------------------------------

.. list-table::
    :header-rows: 1
    :widths: 34 66

    * - This fails
      - Write this
    * - ``color='red'``, ``color=(1, 0, 0)``
      - ``color=0xff0000``: one packed RGB integer
    * - ``colors=`` an (n, 3) array, in ``points``
      - ``colors=`` n packed integers, one per point. ``k3d.mesh`` does take (n, 3) or (n, 4).
    * - ``cmap='viridis'``, ``color_map='viridis'``
      - ``attribute=values, color_map=k3d.matplotlib_color_maps.Viridis``
    * - ``alpha=0.5``
      - ``opacity=0.5``
    * - ``size=``, ``s=``, ``linewidth=``
      - ``point_size=`` in ``points``, ``width=`` in ``line``
    * - positions of shape (n, 2)
      - (n, 3): add a zero column
    * - ``plot.show()``, ``plt.show()``
      - ``plot`` or ``plot.display()`` in a notebook, a file elsewhere

An argument a factory does not know raises ``TypeError`` naming it, and data of the wrong
shape or type raises ``TraitError`` naming the argument. Read the message: it says what was
expected.

----------
The data
----------

- **Sizes are in data units**, not pixels. ``point_size`` defaults to 1.0 and ``width`` of a
  line to 0.01: for data in a unit cube, points of 1.0 cover everything. Start from about one
  hundredth of the extent of the data.
- **Arrays**: positions and vertices are (n, 3). Lists and float64 arrays are converted to
  float32. Indices of a mesh are (m, 3) triangles; quads have to be split.
- **Volumes, voxels and scalar fields are indexed [z, y, x]**, not [x, y, z]. Give
  ``bounds=[xmin, xmax, ymin, ymax, zmin, zmax]`` to place them in space: without it a volume
  and an isosurface fill a unit box around the origin, and voxels take one unit each.
  ``k3d.volume`` takes float32 or float16; a float64 array is converted with a warning.
- **Voxels** are integers: 0 is empty, value ``i`` takes the colour ``color_map[i - 1]``, a
  flat list of packed integers.
- **Colour by value**: ``attribute=`` (one float per point or vertex) with ``color_map=``.
  ``color_range=[lo, hi]`` is taken from the data when left out. The colormaps are in
  ``k3d.matplotlib_color_maps``, ``k3d.paraview_color_maps`` and ``k3d.basic_color_maps``; a
  colormap is a flat list of (value, r, g, b) with value from 0 to 1.
- **Placing an object**: ``translation=[x, y, z]``, ``rotation=[angle, x, y, z]`` (radians,
  around an axis), ``scaling=[sx, sy, sz]``, or ``model_matrix=`` a 4x4 array.
- **Animation**: any array argument can be a dictionary of frames keyed by time as a string,
  ``positions={'0': a, '1': b}``; ``plot.time`` picks the moment. See :ref:`time_series`.

A point cloud coloured by height:

.. code-block:: python3

    import k3d
    import numpy as np

    xyz = np.random.rand(100000, 3)

    plot = k3d.plot()
    plot += k3d.points(xyz, point_size=0.005, shader='flat',
                       attribute=xyz[:, 2], color_map=k3d.matplotlib_color_maps.Viridis)

A triangle mesh coloured per vertex, with its edges:

.. code-block:: python3

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    indices = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.uint32)

    plot = k3d.plot()
    plot += k3d.mesh(vertices, indices, attribute=vertices[:, 2],
                     color_map=k3d.matplotlib_color_maps.Plasma, side='double')
    plot += k3d.mesh(vertices, indices, wireframe=True, color=0x000000)

A scalar field as a volume, and its isosurface. The array is [z, y, x]:

.. code-block:: python3

    z, y, x = np.mgrid[-1:1:64j, -1:1:64j, -1:1:64j].astype(np.float32)
    field = np.exp(-4 * (x ** 2 + y ** 2 + z ** 2))
    bounds = [-1, 1, -1, 1, -1, 1]

    plot = k3d.plot()
    plot += k3d.volume(field, bounds=bounds, color_map=k3d.matplotlib_color_maps.Inferno)

    plot = k3d.plot()
    plot += k3d.marching_cubes(0.5 - field, level=0.0, bounds=bounds, color=0x3f6bc5)

Arrows and a label. Texts are KaTeX, so plain words go in ``\text{}`` or with
``is_html=True``:

.. code-block:: python3

    plot = k3d.plot()
    plot += k3d.vectors(origins=[[0, 0, 0], [1, 0, 0]], vectors=[[0, 0, 1], [0, 1, 0]],
                        color=0xff0000)
    plot += k3d.label('the top', position=[0, 0, 1], is_html=True)

----------
The plot
----------

- ``k3d.plot(height=512, grid_visible=True, background_color=0xffffff, camera_auto_fit=True,
  menu_visibility=True, axes=['x', 'y', 'z'])``. The width is the width of the cell.
- The camera frames the scene by itself. To set it: ``plot.camera = [x, y, z, tx, ty, tz, ux,
  uy, uz]``: position, target, up vector. Setting it by hand needs ``camera_auto_fit=False``,
  or the next added object moves it back.
- ``plot.renderer`` is ``'simple'`` (default), ``'advanced'`` (environment light, ambient
  occlusion) or ``'cinematic'`` (path tracing, needs WebGPU). See :ref:`renderers`.

------------------
When to choose K3D
------------------

Choose it for 3D data shown in a notebook or sent as one HTML file: large point clouds,
meshes with data on them, volumes (CT, MRI, simulations), voxels and segmentations,
isosurfaces, streamlines and vector fields. It draws on the GPU in the browser, so the kernel
can be remote. Do not choose it for 2D charts, statistics plots or dashboards.

Every function with its arguments: :ref:`the reference <api_reference>`.
