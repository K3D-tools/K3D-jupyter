Snowflake
=========

.. admonition:: References

    - :ref:`mesh`
    - :ref:`glb`
    - :ref:`light`
    - :ref:`cinematic`

:download:`snowflake.npz <./assets/snowflake.npz>`
:download:`snowflake_growth.py <./assets/snowflake_growth.py>`
`wooden-staircase.glb <https://raw.githubusercontent.com/gkjohnson/3d-demo-data/main/models/bitterli-rendering-resources/wooden-staircase.glb>`_

.. raw:: html

    <div style="position: relative; width: 100%; padding-bottom: 56.25%; margin-bottom: 1em;">
      <iframe src="https://www.youtube-nocookie.com/embed/hoWDfD6fnig"
              title="A snowflake grows: a path-traced film in K3D"
              style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: 0;"
              allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
              allowfullscreen></iframe>
    </div>

`Watch it on YouTube <https://www.youtube.com/watch?v=hoWDfD6fnig>`_ (4K, 60 fps).

.. figure:: assets/snowflake_4k.webp
   :width: 100%
   :target: ../../_images/snowflake_4k.webp
   :alt: The snowflake in the staircase hall, path traced at 3840 x 2160

   The page's scene path traced at 3840 x 2160 - click for the full resolution.

A snow crystal grown, not modelled, hung in a dark staircase hall among fairy lights and path
traced as cut glass.

The crystal comes from the cellular model of Janko Gravner and David Griffeath,
`Modeling snow-crystal growth: A three-dimensional mesoscopic approach
<https://www.math.ucdavis.edu/~gravner/papers/h3l.pdf>`_ (Phys. Rev. E 79, 011601, 2009). Space
is a stack of hexagonal layers of cells, each holding vapour, a quasi-liquid film or ice. Each step
the vapour diffuses, freezes a little onto the boundary of the crystal, and a boundary cell turns
to ice once enough mass has gathered there - sooner the more ice neighbours it has, so tips and
ridges outgrow the flat faces. Nothing in the rules says "dendrite"; the arms, the side branches and
the ridges along them come out of the diffusion. These are the paper's own parameters for its
prototypical crystal, grown for 60000 steps on a 712 x 712 x 96 lattice - under ten minutes on a laptop
GPU with `CuPy <https://cupy.dev>`_.

The mesh keeps the crystal's terraces. Every column of ice becomes a hexagonal prism, so the basal
faces are flat and clear, like the windows and ridges of a real plate crystal - smooth normals would
have turned it into frosted glass. The outlines of the terraces are then made straight facets along
the lattice directions, which takes away the staircase that the cells leave on edges running across
the lattice and keeps the steps the model really grew. Last, every step is slanted a little, so it
catches the light of the room instead of standing edge-on to the camera.

The material is not ice. Ice bends light with an index of 1.31 and barely splits it into colours,
so a real crystal is clear but quiet. Here it gets a diamond's index, which makes every terrace a
small prism, and ``dispersion=1`` for a little of a diamond's fire - more smears the light into
purple. The flake is 70 cm across, so the room around it stays a room: seen from 3 m through a
long lens, it falls far out of focus.

The lights are the other half. Eight small, bright area lights behind the flake, which its facets
catch, and three soft boxes above and to the sides fill the ice; the camera sees none of them
(``visible_to_camera=False``). Sixty fairy bulbs hang behind it, and the six-bladed aperture turns
them into hexagonal bokeh. A glowing mesh lights nothing in the path tracer, which aims its shadow
rays at lights only, so every bulb also carries a small point light. The hall's own ceiling lamp and
table lamp are switched off, and the plot's ``lighting`` is low: the room is lit by the flake's
lamps alone.

.. code-block:: python3

    import k3d
    import numpy as np
    from k3d.helpers import download

    flake = np.load('snowflake.npz')

    plot = k3d.plot(renderer='cinematic',
                    tone_mapping='aces',
                    lighting=0.05,
                    camera_fov=18.6,
                    cinematic_samples=64,
                    cinematic_bounces=16,
                    cinematic_bokeh_size=0.0733,
                    cinematic_aperture_blades=6)

    plot += k3d.glb(download('https://raw.githubusercontent.com/gkjohnson/3d-demo-data/'
                             'main/models/bitterli-rendering-resources/wooden-staircase.glb'))
    plot += k3d.mesh(flake['vertices'], flake['faces'],
                     flat_shading=True,
                     color=0xFFFFFF,
                     roughness=0.0,
                     ior=2.4,
                     dispersion=1.0,
                     transmission=1.0)
    plot += k3d.light('area', position=[0.3, 0.3, 1.8], target=[0, 0, 1.5],
                      width=0.04, height=0.04, intensity=900, visible_to_camera=False)
    plot.display()

The page's plot scales the flake to 70 cm, stands it in the hall facing the camera, places the
lamps and the fairy lights and sets the focus; its full source is ``plots/snowflake_plot.py``. It
also merges the hall's 775 parts by material, so each of its textures is stored in the page once.

"The Wooden Staircase" is by Wig42, from Benedikt Bitterli's `rendering resources
<https://benedikt-bitterli.me/resources/>`_, licensed `CC BY 3.0
<https://creativecommons.org/licenses/by/3.0/>`_; the glTF file is Garrett Johnson's conversion
from `3d-demo-data <https://github.com/gkjohnson/3d-demo-data>`_.

.. k3d_plot ::
  :filename: plots/snowflake_plot.py

The film
--------

The flake also grows on video, at the top of this page: the crystal forming from its seed, a
camera journey over the finished flake, and three coloured lights orbiting it in the dark hall. The
whole film - the growth recorded step by step, the meshing, the scene, the camera moves, an
animatic, the path-traced render and the edit - is one notebook, `examples/snowflake_film.ipynb
<https://github.com/K3D-tools/K3D-jupyter/blob/main/examples/snowflake_film.ipynb>`_. It grows the
crystal and meshes it with ``snowflake_growth.py`` (download above).
