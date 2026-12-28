import hashlib
import html
import importlib.util
import os
import shutil

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)


# an embed above this, or a path-traced one, is left out of the page until it is clicked
HEAVY = 2 * 1024 * 1024


def poster(plot, path):
    """A picture of the plot as it opens, for the page to show in its place."""
    from k3d.headless import get_headless_driver, k3d_remote

    renderer = plot.renderer

    # a path-traced picture would cost the build an hour
    if renderer == 'cinematic':
        plot.renderer = 'advanced'

    headless = k3d_remote(plot, get_headless_driver(), width=900, height=plot.height)

    try:
        headless.sync(hold_until_refreshed=True)
        image = headless.get_screenshot()
    finally:
        headless.close()
        plot.renderer = renderer

    with open(path, 'wb') as f:
        f.write(image)


class K3D_Plot(SphinxDirective):
    """ Sphinx class for execute_code directive
    """
    has_content = False
    required_arguments = 0
    optional_arguments = 2

    option_spec = {
        'filename': directives.path,
        'screenshot': directives.flag
    }

    def run(self):
        """ Executes python code for an RST document, taking input from content or from a filename
        :return:
        """

        filename = self.options.get('filename')
        path = self.env.doc2path(self.env.docname)
        code_path = os.path.join(os.path.dirname(path), filename)
        image_filepath = os.path.join(os.path.dirname(path),
                                      os.path.splitext(os.path.basename(filename))[0] + '.png')

        if 'screenshot' in self.options and os.path.isfile(image_filepath):
            return []

        from k3d.plot import Plot

        plots = []
        get_snapshot = Plot.get_snapshot

        def remembering(plot, *args, **kwargs):
            plots.append(plot)

            return get_snapshot(plot, *args, **kwargs)

        spec = importlib.util.spec_from_file_location("module.name", code_path)
        foo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(foo)
        Plot.get_snapshot = remembering

        try:
            code_results = foo.generate()
        finally:
            Plot.get_snapshot = get_snapshot

        output = []

        if 'screenshot' in self.options:
            with open(image_filepath, 'wb') as image:
                image.write(code_results)
        elif plots and (len(code_results) > HEAVY or plots[-1].renderer == 'cinematic'):
            output.append(nodes.raw('', self.deferred(code_path, code_results, plots[-1]), format='html'))
        else:
            output.append(nodes.raw('', code_results, format='html'))

        return output

    def deferred(self, code_path, code_results, plot):
        """The embed as a file of its own, and what the page shows until it is asked for."""
        with open(code_path, 'rb') as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:10]

        name = '%s-%s' % (os.path.splitext(os.path.basename(code_path))[0], digest)
        folder = os.path.join(self.env.app.outdir, '_plots')
        os.makedirs(folder, exist_ok=True)

        with open(os.path.join(folder, name + '.html'), 'w', encoding='utf-8') as f:
            f.write(code_results)

        root = '../' * self.env.docname.count('/')
        picture = os.path.join(folder, name + '.png')
        stem = os.path.splitext(os.path.basename(code_path))[0]
        thumbnail = os.path.join(self.env.srcdir, 'gallery', stem.removesuffix('_plot') + '_thumbnail.png')
        # a picture kept beside the script wins: the place for a path-traced one made by hand
        kept = os.path.splitext(code_path)[0] + '_poster.png'

        if os.path.isfile(kept):
            thumbnail = kept

        # keyed by the script: an unchanged plot is not rendered again
        if not os.path.isfile(picture):
            if os.path.isfile(thumbnail):
                # the gallery has rendered this one already, path traced where it is cinematic
                shutil.copy(thumbnail, picture)
            else:
                try:
                    poster(plot, picture)
                except TimeoutError:
                    logger.warning('k3d_plot: no picture of %s, it took too long to render', stem)

        image = ''

        if os.path.isfile(picture):
            image = '<img src="%s_plots/%s.png" alt="%s" loading="lazy">' % (root, name, html.escape(stem))

        size = len(code_results) / 1024 / 1024
        size = '%.0f MB' % size if size >= 1 else '%.0f kB' % (size * 1024)
        what = 'path-traced' if plot.renderer == 'cinematic' else 'interactive'

        return (
            '<div class="k3d_deferred" style="height:%dpx" data-src="%s_plots/%s.html">'
            '%s'
            '<button type="button">Load the %s plot (%s)</button>'
            '</div>'
        ) % (plot.height, root, name, image, what, size)
