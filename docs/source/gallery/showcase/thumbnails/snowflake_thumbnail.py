import importlib.util
import io
import os

from PIL import Image

from k3d.headless import get_headless_driver, k3d_remote

# the scene and the budget are the page's
WIDTH = 800
HEIGHT = 800
# traced at twice the size and scaled down: at 800 pixels the facets of the flake are smaller than
# a pixel, and the denoiser blends them into frost; averaged down from 1600 they stay glass
SUPERSAMPLE = 2
# a longer lens than the page's: in the gallery's small tile the flake fills the frame
ZOOM = 1.3


def generate():
    path = os.path.join(os.path.abspath(os.path.dirname(__file__)), '../plots/snowflake_plot.py')
    spec = importlib.util.spec_from_file_location('snowflake_plot', path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)

    plot = page.scene()
    plot.camera_fov = page.FOV / ZOOM

    headless = k3d_remote(plot, get_headless_driver(),
                          width=WIDTH * SUPERSAMPLE, height=HEIGHT * SUPERSAMPLE)
    headless.sync(hold_until_refreshed=True)

    png = headless.get_screenshot()
    headless.close()

    image = Image.open(io.BytesIO(png)).convert('RGB').resize((WIDTH, HEIGHT), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, format='PNG')
    return out.getvalue()
