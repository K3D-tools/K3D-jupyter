"""Real k3d widgets on one side, the built widget.mjs in a browser on the other.

The comm between them is a queue: pump() carries the messages both ways until neither side has
anything left to say, so a test sees exactly what a notebook would send and nothing in between.
"""
import base64
import functools
import http.server
import itertools
import json
import os
import shutil
import tempfile
import threading
import time
from io import BytesIO

import numpy as np
from ipywidgets.widgets import widget as ipywidget
from PIL import Image

import k3d
from k3d.headless import get_headless_driver

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "widget_page.html")
CAMERA = [2, -3, 1.2, 0, 0, 0, 0, 0, 1]


class _Comm:
    def __init__(self, bridge, comm_id=None, data=None, buffers=None):
        self.comm_id = comm_id or "comm-%d" % next(bridge.ids)
        self.queue = bridge.queue
        self.receive = None
        bridge.comms[self.comm_id] = self
        self.queue.append(("open", self.comm_id, data, buffers or []))

    def send(self, data=None, metadata=None, buffers=None):
        self.queue.append(("message", self.comm_id, data, buffers or []))

    def on_msg(self, callback):
        self.receive = callback

    def close(self, *args, **kwargs):
        self.queue.append(("close", self.comm_id, {}, []))


def _plain(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()

    raise TypeError(type(value))


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class Bridge:
    def __init__(self):
        self.ids = itertools.count()
        self.queue = []
        self.comms = {}
        # what the page sent: (comm id, message)
        self.sent = []
        # sizes of the buffers of each of them
        self.sent_buffers = []

        self.create_comm = ipywidget.comm.create_comm
        ipywidget.comm.create_comm = lambda **kwargs: _Comm(
            self, kwargs.get("comm_id"), kwargs.get("data"), kwargs.get("buffers"))

        self.directory = tempfile.mkdtemp()
        shutil.copy(PAGE, self.directory)
        self.server = http.server.ThreadingHTTPServer(
            ("localhost", 0), functools.partial(_Quiet, directory=self.directory))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

        self.browser = get_headless_driver()
        self.browser.set_window_size(1000, 900)
        self.browser.get("http://localhost:%d/widget_page.html" % self.server.server_port)

    def close(self):
        ipywidget.comm.create_comm = self.create_comm
        self.browser.quit()
        self.server.shutdown()
        shutil.rmtree(self.directory, ignore_errors=True)

    def js(self, code, *args):
        return self.browser.execute_script(code, *args)

    def take(self):
        """The messages waiting for the page, in the form push() reads."""
        messages, self.queue[:] = list(self.queue), []

        return [{"type": kind, "id": comm_id, "data": json.loads(json.dumps(data, default=_plain)),
                 "buffers": [base64.b64encode(bytes(b)).decode() for b in buffers]}
                for kind, comm_id, data, buffers in messages]

    def _exchange(self):
        messages = self.take()

        if messages:
            self.js("push(arguments[0])", messages)

        answers = self.js("return outbox.splice(0)")

        for answer in answers:
            self.sent.append((answer["id"], answer["data"]))
            self.sent_buffers.append([len(b) * 3 // 4 for b in answer["buffers"]])
            self.comms[answer["id"]].receive({
                "content": {"data": dict(answer["data"])},
                "buffers": [memoryview(base64.b64decode(b)) for b in answer["buffers"]],
            })

        return len(messages) + len(answers)

    def pump(self, quiet=0.4, until=None, timeout=30):
        """Exchange messages until nothing moved for `quiet` seconds, or `until()` holds."""
        last = start = time.time()

        while time.time() - start < timeout:
            if self._exchange():
                last = time.time()
            if until is not None and until():
                return
            if until is None and time.time() - last > quiet:
                return

            time.sleep(0.02)

        raise TimeoutError("the widget never settled")

    def plot(self, *objects, **kwargs):
        plot = k3d.plot(grid_visible=False, axes_helper=0, camera_auto_fit=False, height=360,
                        screenshot_scale=1.0, **kwargs)
        plot.camera = CAMERA

        for obj in objects:
            plot += obj

        return plot

    def show(self, plot, name="view"):
        self._exchange()
        self.js("show(arguments[0], arguments[1])", plot.comm.comm_id, name)
        self.pump(until=lambda: self.js("return Boolean(plot(arguments[0]))", name))
        self.js("return plot(arguments[0]).ready.then(function () { return true; })", name)
        self.pump()

    def hide(self, *names):
        for name in names:
            self.js("hide(arguments[0])", name)

        self.pump()

    def image(self, name="view"):
        self.pump()
        data = self.js(
            "return plot(arguments[0]).getScreenshot(1, true)"
            ".then(function (c) { return c.toDataURL().split(',')[1]; })", name)

        return np.asarray(Image.open(BytesIO(base64.b64decode(data))).convert("RGB")).astype(int)

    def json(self, obj, key, name="view"):
        """A trait as the page's own description of the object holds it."""
        return self.js(
            "var v = plot(arguments[0]).getWorld().ObjectsListJson[arguments[1]][arguments[2]];"
            "return v && v.data ? Array.from(v.data) : v;", name, obj.id, key)

    def slide(self, obj, controller, value, name="view"):
        """Move a control of the object's folder in the panel."""
        self.js("plot(arguments[0]).gui_map[arguments[1]].controllersMap[arguments[2]]"
                ".setValue(arguments[3])", name, obj.id, controller, value)
        self.pump()

    def pointer(self, kind, x, y, name="view", button="left", held=False):
        left, top = self.js("var r = views[arguments[0]].el.getBoundingClientRect();"
                            "return [r.left, r.top];", name)
        moving = kind == "mouseMoved"
        self.browser.execute_cdp_cmd("Input.dispatchMouseEvent", {
            "type": kind, "x": left + x, "y": top + y, "button": "none" if moving and not held else button,
            "buttons": {"left": 1, "middle": 4}[button] if kind == "mousePressed" or held else 0,
            "clickCount": 0 if moving else 1,
            "pointerType": "mouse",
        })

    def click(self, x, y, name="view"):
        self.pointer("mouseMoved", x, y, name)
        time.sleep(0.05)
        self.pointer("mousePressed", x, y, name)
        self.pointer("mouseReleased", x, y, name)
        self.pump()

    def drag(self, start, end, name="view", button="left", release=True):
        self.pointer("mouseMoved", *start, name)
        time.sleep(0.05)
        self.pointer("mousePressed", *start, name, button)

        for part in np.linspace(0, 1, 7)[1:]:
            x, y = np.add(start, np.subtract(end, start) * part).tolist()
            self.pointer("mouseMoved", x, y, name, button, held=True)
            time.sleep(0.04)

        if release:
            self.pointer("mouseReleased", *end, name, button)

        self.pump()

    def errors(self):
        return self.js("return errors.splice(0)")
