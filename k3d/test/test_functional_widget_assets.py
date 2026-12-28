"""The denoiser weights and the BVH worker come from the kernel, and a kernel answers when its
cell is over: what comes late is used, an image the kernel asked for waits for it, and an image
nobody in the kernel waits for says in the plot that it went without.
"""
import base64
import time
from io import BytesIO

import numpy as np
from PIL import Image

import k3d

VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], np.uint32)
# the page makes it and nothing is carried to or from the kernel meanwhile: a busy kernel
SHOT = "return plot('view').getScreenshot(1, true).then(function (c) { return c.toDataURL().split(',')[1]; })"
NOTICES = """
window.notices = [];
new MutationObserver(function (records) {
    records.forEach(function (r) {
        r.addedNodes.forEach(function (n) { notices.push(n.textContent || ''); });
    });
}).observe(document.body, { childList: true, subtree: true });
"""


def pixels(data):
    return np.asarray(Image.open(BytesIO(base64.b64decode(data))).convert("RGB")).astype(int)


def differing(a, b):
    return int((np.abs(a - b).max(axis=2) > 6).sum())


def asked(bridge, name):
    return any(m["data"].get("content", {}).get("name") == name for m in bridge.js("return outbox"))


def test_what_the_kernel_sends_late_is_used(bridge):
    plot = bridge.plot(k3d.mesh(VERTICES, FACES, color=0xFF8800), renderer="cinematic",
                       cinematic_samples=4, cinematic_seed=1, cinematic_denoise=0.0)
    plot.height = 180
    plot.camera = [2, -3, 1.2, 0.3, 0.3, 0.3, 0, 0, 1]
    bridge.show(plot)
    bridge.browser.set_script_timeout(900)
    bridge.js(NOTICES)

    spike = "var mode = plot('view').__cinematicSpike();"
    bridge.js(spike + "mode.setWorkerThreshold(0); mode.invalidateScene();")

    # no worker from a busy kernel: the BVH is built on the main thread, after a while
    traced = pixels(bridge.js(SHOT))
    assert bridge.js(spike + "return mode.lastBuild().worker") is False
    assert asked(bridge, "k3d-bvh-worker.mjs")

    # its source comes after the build that wanted it, and the next build has it
    bridge.pump()
    bridge.js(spike + "mode.invalidateScene();")
    assert differing(pixels(bridge.js(SHOT)), traced) == 0
    assert bridge.js(spike + "return mode.lastBuild().worker") is True
    bridge.js(spike + "mode.setWorkerThreshold(null); mode.invalidateScene();")

    # the Screenshot button with a kernel that does not answer: not denoised, and said so
    plot.cinematic_denoise = 1.0
    bridge.pump()
    start = time.time()
    button = pixels(bridge.js(SHOT))
    assert differing(button, traced) == 0
    assert any("not denoised" in notice for notice in bridge.js("return notices")), bridge.js("return notices")
    assert asked(bridge, "rt_hdr_alb_nrm.tza")
    waited = time.time() - start

    # the kernel asks for an image and goes on with its cell: the weights it sends after are waited for
    plot.fetch_screenshot(only_canvas=True)
    bridge.js("push(arguments[0])", bridge.take())
    time.sleep(max(14, waited + 4))
    bridge.pump(until=lambda: plot.screenshot != "", timeout=600)
    late = pixels(plot.screenshot)

    plot.screenshot = ""
    plot.fetch_screenshot(only_canvas=True)
    bridge.pump(until=lambda: plot.screenshot != "", timeout=600)
    idle = pixels(plot.screenshot)

    assert differing(late, traced) > 100
    assert differing(late, idle) == 0
    assert plot._open_requests == {}
    assert bridge.errors() == []
