# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import shutil
import sys
import time

from source.k3d_directives import llms
from source.k3d_directives.plot import K3D_Plot

sys.path.insert(0, os.path.abspath('../..'))

# -- Project information -----------------------------------------------------

project = 'K3D-jupyter'
author = 'Artur Trzęsiok, Marcin Kostur, Tomasz Gandor, Thomas Mattone'
copyright = time.strftime('%Y') + ' ' + author

# The full version, including alpha/beta/rc tags, read from the package being documented
from k3d._version import __version__  # noqa: E402

release = __version__
version = '.'.join(release.split('.')[:2])

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.doctest',
    'sphinx.ext.intersphinx',
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx.ext.mathjax',
    'sphinx.ext.ifconfig',
    'sphinx.ext.viewcode',
    'sphinx.ext.githubpages',
    'sphinx_copybutton',
    'sphinx.ext.napoleon',
    # meta description, og:/twitter: cards, canonical, sitemap - the pages had none
    'sphinxext.opengraph',
    'sphinx_sitemap',
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The root document.
root_doc = 'index'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'pydata_sphinx_theme'

# both extensions build absolute URLs from this and emit nothing without it
html_baseurl = 'https://k3d-jupyter.org/'

# single-version docs: the default scheme would write /en/latest/ prefixes into the sitemap
sitemap_url_scheme = '{link}'

ogp_site_url = html_baseurl
ogp_site_name = 'K3D-jupyter'
ogp_type = 'website'
ogp_enable_meta_description = True
# one shared card; per-page og:image via page metadata is a follow-up
ogp_image = 'https://k3d-jupyter.org/_static/og-image.png'
ogp_image_alt = 'Blood-flow streamlines coloured by velocity inside a wireframe vessel wall, rendered by K3D-jupyter'
# without summary_large_image some unfurlers fall back to a small thumbnail
ogp_custom_meta_tags = [
    '<meta name="twitter:card" content="summary_large_image" />',
]

html_theme_options = {
    "show_prev_next": False,
    "analytics": {
        "google_analytics_id": 'G-GQTG5K6702',
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/K3D-tools/K3D-jupyter",
            "icon": "fab fa-github",
            "type": "fontawesome",
        },
        {
            "name": "PyPi",
            "url": "https://pypi.org/project/k3d/",
            "icon": "fas fa-box-open",
            "type": "fontawesome",
        },
        {
            "name": "Conda",
            "url": "https://anaconda.org/conda-forge/k3d",
            "icon": "fas fa-circle-notch",
            "type": "fontawesome",
        },
        {
            "name": "Support K3D",
            "url": "https://k3d-jupyter.org/support.html",
            "icon": "fas fa-heart",
            "type": "fontawesome",
        }
    ]
}

html_sidebars = {
    "index": ["sidebar_index", "search-field"],
    "gallery/index": [],
    "**": ["search-field", "sidebar-nav-bs"],
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# copied to the site root; serves robots.txt, which was 404
html_extra_path = ['_extra']


def setup(app):
    shutil.copy('./../js/dist/standalone.js', './source/_static/k3d.js')
    shutil.copy('./../js/dist/standalone.js', './source/_static/standalone.js')
    # a sibling of the bundle, or the embeds build their BVH on the main thread
    shutil.copy('./../js/dist/k3d-bvh-worker.js', './source/_static/k3d-bvh-worker.js')
    # the same for the denoiser weights, or the embeds show the cinematic image undenoised
    for name in ('rt_hdr_alb_nrm.tza', 'rt_hdr.tza'):
        shutil.copy('./../js/dist/' + name, './source/_static/' + name)
    # js/node_modules, not the root tree: the root manifest declares no dependencies
    shutil.copy('./../js/node_modules/requirejs/require.js', './source/_static/require.js')

    # one shared sideload for every embed on the site: without it a kernel-less
    # page degrades the photographic environment names to the neutral preset
    import k3d.environments
    k3d.environments.save_js('./source/_static/k3dEnvironments.js')

    try:
        app.add_css_file('style.css')
        app.add_javascript('require.js')
        app.add_javascript('k3d.js')
        app.add_javascript('k3dEnvironments.js')
        app.add_javascript('k3d-deferred.js')
    except AttributeError:
        app.add_css_file('style.css')
        app.add_js_file('require.js')
        app.add_js_file('k3d.js')
        app.add_js_file('k3dEnvironments.js')
        app.add_js_file('k3d-deferred.js')

    app.add_directive('k3d_plot', K3D_Plot)
    # a Markdown twin of every page, llms.txt and llms-full.txt
    llms.setup(app)
