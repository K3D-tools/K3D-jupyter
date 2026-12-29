# K3D Jupyter

[![Downloads](https://static.pepy.tech/badge/k3d)](https://pepy.tech/project/k3d)
[![Downloads](https://static.pepy.tech/badge/k3d/month)](https://pepy.tech/project/k3d)
[![Anaconda-Server Badge](https://anaconda.org/conda-forge/k3d/badges/downloads.svg)](https://anaconda.org/conda-forge/k3d)
[![CodeQL](https://github.com/K3D-tools/K3D-jupyter/workflows/CodeQL/badge.svg)](https://github.com/K3D-tools/K3D-jupyter/actions)
[![GitHub Sponsor](https://img.shields.io/github/sponsors/K3D-tools?label=Sponsor&logo=GitHub)](https://github.com/sponsors/K3D-tools)
[![Mentioned in Awesome VTK](https://awesome.re/mentioned-badge.svg)](https://github.com/tkoyama010/awesome-vtk)
[![ascl:2610.001](https://img.shields.io/badge/ascl-2610.001-blue.svg?colorB=262255)](https://ascl.net/2610.001)

<div>

<img src="https://k3d-jupyter.org/_static/logo.png" width="25%" align="right">

K3D lets you create 3D plots backed by WebGPU (WebGL2 where the browser has no WebGPU) with high-level API (surfaces, isosurfaces, voxels,
mesh, point clouds, vtk objects, volume renderer, colormaps, etc). The primary aim of K3D-jupyter is
to be easy to use as a standalone package like matplotlib, but also to allow interoperation with
existing libraries as VTK. K3D can be run as:

- Jupyter Notebook / JupyterLab widget (anywidget) 🚀
- Google Colab widget 🎉
- VS Code notebooks 🧩
- Standalone HTML/JS 📑

Since 3.0.0 a plot also chooses how it is lit, through `plot.renderer`: `simple` (the
default rasteriser), `advanced` (image-based lighting with ambient occlusion) or `cinematic`
(progressive path tracing). **`cinematic` is experimental** — it needs WebGPU, does not cover
every object (`volume_slice` is not drawn, `mip` stays
outside the light simulation, only the first `volume` is path traced), and its API and
output may still change; `simple` and `advanced` are the stable choices. See
[Renderers](https://k3d-jupyter.org/user/renderers.html).

Documentation: [https://k3d-jupyter.org](https://k3d-jupyter.org)
</div>

## Showcase:

Two frames from the renderers 3.0.0 added, both produced by the code in this repository —
click either one for how it works.

[![Curl-noise pearls under the advanced renderer](imgs/advanced_curl_pearls.png)](https://k3d-jupyter.org/user/renderers.html)

`advanced`: image-based lighting and ambient occlusion. A million analytic sphere impostors,
with the occlusion in the crevices between strands doing the sculpting.

[![A ring read from glTF, path traced](imgs/cinematic_ring.png)](https://k3d-jupyter.org/gallery/showcase/gltf-ring.html)

`cinematic`: progressive path tracing. A Draco-compressed glTF read with `k3d.glb`: the stones
refract with an index of 2.09 and throw light between their facets, the gold reflects the
studio around it. 256 samples, denoised with Open Image Denoise. Model: "Sasha" by saber7711,
CC-BY.

![points_cloud](imgs/points_cloud.gif)

![streamlines](imgs/streamlines.gif)

![volume_rendering](imgs/vr.gif)

![volume_slide_view](imgs/volume_slide.gif)

![transfer_function_editor](imgs/tf_edit.gif)

### YouTube:

Click to watch at YouTube:

[![Snow crystal grows (path tracing)](https://i3.ytimg.com/vi/hoWDfD6fnig/maxresdefault.jpg)](https://www.youtube.com/watch?v=hoWDfD6fnig)

[![Volume renderer](https://i3.ytimg.com/vi/zCeQ_ZXy_Ps/maxresdefault.jpg)](https://www.youtube.com/watch?v=zCeQ_ZXy_Ps)

[![Volume renderer](https://i3.ytimg.com/vi/9evYSq3ieVs/maxresdefault.jpg)](https://www.youtube.com/watch?v=9evYSq3ieVs)

[![Volume renderer](https://i3.ytimg.com/vi/DbCiauTuJrU/maxresdefault.jpg)](https://www.youtube.com/watch?v=DbCiauTuJrU)

[![Volume renderer](https://i3.ytimg.com/vi/wIbBpUlB5vc/maxresdefault.jpg)](https://www.youtube.com/watch?v=wIbBpUlB5vc)

## Try it Now!

Watch: [Interactive showcase gallery](https://k3d-jupyter.org/gallery/index.html)

Run: the notebooks in [examples/](https://github.com/K3D-tools/K3D-jupyter/tree/main/examples), most of them a
single feature each.

## For AI agents and LLMs

Writing K3D code with a language model? Point it at
[k3d-jupyter.org/user/agents.md](https://k3d-jupyter.org/user/agents.md): one page on what differs from
matplotlib, plotly and pyvista, and on making an HTML file or a PNG where there is no notebook. The
documentation is also there as plain text: an index at [llms.txt](https://k3d-jupyter.org/llms.txt),
everything in one file at [llms-full.txt](https://k3d-jupyter.org/llms-full.txt), and any page as Markdown by
replacing `.html` with `.md`.

## Installation

K3D-jupyter needs Python 3.9 or newer and a browser with WebGPU or WebGL2. Plots draw through WebGPU
(current Chrome and Edge have it) and fall back to WebGL2 on their own where the browser has none;
only the `cinematic` renderer needs WebGPU.

### PyPI

To install from PyPI use pip:

    $ pip install k3d

### Conda/Anaconda

To install from conda-forge use:

    $ conda install -c conda-forge k3d

### Google Colab

Since 3.0.0 (the anywidget migration) no extra steps are needed:

    !pip install k3d

`import k3d` and plot - custom widget activation and the text protocol
are no longer required.

### Installing directly from GitHub

To install directly from this repository (requires git and node.js + npm to build):

    $ pip install git+https://github.com/K3D-tools/K3D-jupyter

This also makes possible installing the most up-to-date development version (same requirements):

    $ pip install git+https://github.com/K3D-tools/K3D-jupyter@devel

To install any historical version, replace `devel` above with any tag or commit hash.

### Source

For a development installation (requires npm and node.js),

    $ git clone https://github.com/K3D-tools/K3D-jupyter.git
    $ cd K3D-jupyter
    $ pip install -e .

No separate JupyterLab extension step is needed - the widget ships its own
frontend module (anywidget).

### Code of Conduct

K3D-jupyter follows the Python Software Foundation Code of Conduct in everything we do.

## Support K3D

K3D is MIT-licensed and stays that way - nothing is held back for paying users.
If it saves you time, you can help keep it maintained:

- **Cite it** - the metadata is in [CITATION.cff](CITATION.cff); K3D is also listed in the
  Astrophysics Source Code Library as [ascl:2610.001](https://ascl.net/2610.001)
- **Sponsor it** - [GitHub Sponsors](https://github.com/sponsors/K3D-tools), any amount
- **Support plans, sponsored features and integration help** for labs and companies,
  with an invoice - [k3d-jupyter.org/support.html](https://k3d-jupyter.org/support.html)

## Kudos

- [Jupyter](https://jupyter.org) is my ❤️
- [OpenDreamKit](https://opendreamkit.org) is 🚀
- [Three.js](https://threejs.org) is 🥇
- The `cinematic` renderer traces its light with
  [three-gpu-pathtracer](https://github.com/gkjohnson/three-gpu-pathtracer) and
  [three-mesh-bvh](https://github.com/gkjohnson/three-mesh-bvh) by Garrett Johnson - thank you 🙏
- Its denoiser is Intel's [Open Image Denoise](https://www.openimagedenoise.org), run in the browser by
  [oidn-webgpu](https://github.com/pissang/oidn-webgpu)

## Acknowledgments

<table class="none">
<tr>
<td>
<img src="http://opendreamkit.org/public/logos/Flag_of_Europe.svg" width="128">
</td>
<td>
Research Infrastructure project
This package was created as part of the Horizon 2020 European
<a href="https://opendreamkit.org/">OpenDreamKit</a>
(grant agreement <a href="https://opendreamkit.org/">#676541</a>).
</td>
</tr>
</table>

