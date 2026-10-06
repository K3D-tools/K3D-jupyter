# Pinned by digest, for the same reason CHROME_VERSION below is pinned and spelled out at
# length: the references are tied to a rasterizer. Chrome draws the geometry, but glyphs go
# through freetype, which comes from this base - so a floating `python:3.12-slim` moves text
# antialiasing on every rebuild exactly the way a floating Chrome moves everything else.
# This digest is Debian trixie with libfreetype6 2.13.3+dfsg-1+deb13u1, which is what drew the
# committed references. Raising it is expected to require regenerating the text references.
FROM python:3.12-slim@sha256:3d5ed973e45820f5ba5e46bd065bd88b3a504ff0724d85980dcd05eab361fcf4 AS swiftshader

# Chrome ships SwiftShader with its Subzero JIT, whose code for the path tracer's compute
# kernels runs 4-5x slower than the same SwiftShader built with the LLVM backend (measured on
# the cinematic suite: a 640x360 16-sample frame in 15.9 s against 4.3 s). The LLVM build below
# replaces Chrome's copy; Chrome loads it by file name, so nothing else changes. The in-tree
# LLVM 16 rather than the default LLVM 10: it compiles a kernel 8 s faster and runs it 10%
# faster, and the JIT's optimisation level (REACTOR_DEFAULT_OPT_LEVEL) changes nothing. Pinned like
# Chrome, and for the same reason: the two JITs differ by a few pixels per image. The sources
# and the build tree are removed in the same layer, so the cache holds the 20 MB library only.
RUN apt-get update && apt-get install -y -qq \
        git cmake ninja-build build-essential libx11-dev libxext-dev \
    && rm -rf /var/lib/apt/lists/*
ARG SWIFTSHADER_COMMIT=1e80438d2b93ef36a7c05f8d2b81233bac0e3d16
RUN mkdir -p /build/ss && cd /build/ss && git init -q \
    && git remote add origin https://swiftshader.googlesource.com/SwiftShader \
    && (git fetch -q --depth=1 origin "${SWIFTSHADER_COMMIT}" || git fetch -q origin "${SWIFTSHADER_COMMIT}") \
    && git checkout -q FETCH_HEAD \
    && cmake -G Ninja -S /build/ss -B /build/out -DCMAKE_BUILD_TYPE=Release -DREACTOR_BACKEND=LLVM \
        -DSWIFTSHADER_LLVM_VERSION=16.0 \
        -DSWIFTSHADER_BUILD_TESTS=OFF -DSWIFTSHADER_BUILD_PVR=OFF -DSWIFTSHADER_WARNINGS_AS_ERRORS=OFF \
    && ninja -C /build/out vk_swiftshader \
    && mkdir -p /out && cp /build/out/libvk_swiftshader.so /out/ \
    && rm -rf /build

FROM python:3.12-slim@sha256:3d5ed973e45820f5ba5e46bd065bd88b3a504ff0724d85980dcd05eab361fcf4

SHELL ["/bin/bash", "--login", "-c"]

# update and install have to share a layer: a cached `apt-get update` goes stale as soon as the
# distro moves package versions, and the install then 404s on files the cached index still lists.
# libgconf-2-4 is gone: it does not exist past bullseye, and Chrome stopped needing it long ago.
RUN apt-get update && apt-get install -y -qq \
        curl wget unzip libglib2.0-0 libnss3 libfontconfig1 \
    && rm -rf /var/lib/apt/lists/*

# Chrome and chromedriver are pinned together.
#
# The image-comparison references in k3d/test/references are tied to a specific rasterizer, so a
# Chrome that moves with each rebuild silently invalidates them - text and line antialiasing
# shift. Google's apt repo and the _current_ .deb only ever carry the newest release, so the
# pinned build comes from Chrome for Testing, which is an archive.
#
# Raising this version is expected to require regenerating the reference images.
ARG CHROME_VERSION=152.0.7977.42
ARG CFT=https://storage.googleapis.com/chrome-for-testing-public

# One layer, with its own apt-get update: the stable .deb is installed purely so that apt
# resolves Chrome's runtime libraries for us (deriving them from the package beats maintaining
# the list by hand), and the pinned Chrome for Testing binaries then replace what it provided.
#
# The stable package is then REMOVED, and that removal is what makes the pin real. It installs
# whatever `_current_` means on the day of the build, so the image used to hold two browsers:
# the pinned one behind /usr/bin/google-chrome and a floating one at /opt/google/chrome. Which
# of them ran was decided by the selenium version - 4.36 took the symlink, 4.48 detects the
# installed stable build and drives that instead, silently rendering the references with a
# browser nobody pinned. apt-get remove keeps the resolved libraries; only the browser goes.
RUN apt-get update \
    && wget -q https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb \
    && (dpkg --install google-chrome-stable_current_amd64.deb || apt-get -f install -y) \
    && rm google-chrome-stable_current_amd64.deb \
    && apt-get remove -y google-chrome-stable && rm -rf /opt/google \
    && wget -q -O /tmp/chrome.zip "${CFT}/${CHROME_VERSION}/linux64/chrome-linux64.zip" \
    && unzip -q /tmp/chrome.zip -d /opt && rm /tmp/chrome.zip \
    && ln -sf /opt/chrome-linux64/chrome /usr/bin/google-chrome \
    && ln -sf /opt/chrome-linux64/chrome /usr/bin/google-chrome-stable \
    && wget -q -O /tmp/chromedriver.zip "${CFT}/${CHROME_VERSION}/linux64/chromedriver-linux64.zip" \
    && unzip -q /tmp/chromedriver.zip -d /opt && rm /tmp/chromedriver.zip \
    && ln -sf /opt/chromedriver-linux64/chromedriver /usr/local/bin/chromedriver \
    && rm -rf /var/lib/apt/lists/* \
    && google-chrome --version && chromedriver --version

# the LLVM-backend SwiftShader from the stage above, in place of Chrome's Subzero build
COPY --from=swiftshader /out/libvk_swiftshader.so /opt/chrome-linux64/libvk_swiftshader.so


RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/master/install.sh | bash
RUN nvm install v22

COPY requirements.txt .
RUN pip install -r requirements.txt
# chromedriver comes from Chrome for Testing above, pinned to the same build as Chrome, so
# chromedriver-binary is deliberately absent: nothing imported it, and the wheel it installed
# tracked a different Chrome major than the one in this image.
# jupyterlab is here to run Lab for manual widget testing; hatch-jupyter-builder is what the
# wheel build (`python -m build`) runs on.
# pixelmatch and ruff are pinned for the same reason CHROME_VERSION is: pixelmatch decides
# whether a visual test passes, and ruff is the lint gate - neither should move on a rebuild.
# webdriver-manager is gone with chromedriver-binary: nothing imported it either.
RUN pip install pytest pytest-xdist pixelmatch==0.4.0 flask selenium scikit-image vtk DracoPy build twine \
        jupyterlab hatch-jupyter-builder ruff==0.16.5 DracoPy

# `cd docs && make html` needs these. pyvista and SimpleITK are imported by gallery thumbnail
# scripts, so the build fails on the first one without them rather than skipping the page.
# make is absent from the slim base image; kept in its own layer so that adding it does not
# invalidate the pinned Chrome download above.
RUN apt-get update && apt-get install -y -qq make && rm -rf /var/lib/apt/lists/*
COPY docs/requirements.txt docs-requirements.txt
RUN pip install -r docs-requirements.txt

# No labextension registration: since the anywidget migration the frontend module travels with
# the widget state (k3d/static/widget.mjs served over the comm), so an editable install is the
# whole setup - `jupyter labextension develop` has nothing to register any more.

WORKDIR /opt/app/src

CMD ["/bin/bash"]
