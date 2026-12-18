import os

import numpy as np

import k3d
from k3d.helpers import download

# the page traces in the reader's browser. Glass needs the bounces: a ray crosses two faces of
# every terrace it meets, and light that runs out of bounces inside the ice comes out black.
SAMPLES = 64
BOUNCES = 16

HERE = os.path.abspath(os.path.dirname(__file__))
FLAKE = os.path.join(HERE, '../assets/snowflake.npz')
# Bitterli's wooden staircase (CC BY 3.0), as Garrett Johnson's glTF conversion, fetched once
ROOM_URL = ('https://raw.githubusercontent.com/gkjohnson/3d-demo-data/main/'
            'models/bitterli-rendering-resources/wooden-staircase.glb')

UP = np.array([0.0, 0.0, 1.0])
# a long lens from the hall, 3 m from the flake, so the room behind it falls far out of focus
EYE = np.array([0.0324, -3.2, 1.5])
VIEW = np.array([0.0, 1.0, 0.0])
FOV = 18.6
DISTANCE = 3.0
BOKEH = 0.0733         # the lens aperture, in metres of the room

FLAKE_SIZE = 0.7       # across the arms, in metres: a snowflake the size of a window
FLAKE_LIFT = 0.05      # above the line of sight
FLAKE_TILT = 30        # degrees, leaning back towards the light above
FLAKE_SPIN = 8         # degrees about its own axis, so no arm points straight up

# small, bright lamps behind the flake that its facets catch, and three soft boxes that fill the
# ice with light from above and the sides: azimuth and elevation in degrees seen from the flake -
# azimuth 0 beside the camera, 180 behind the flake - then distance, width and height in metres
# and intensity
LAMPS = [(az, el, 0.55, 0.04, 0.04, 900.0) for az in (-165, -130, 130, 165) for el in (-35, 35)]
SOFT_BOXES = [(180, 70, 0.8, 1.0, 0.6, 25.0), (110, 10, 0.8, 0.6, 1.0, 25.0), (-110, 10, 0.8, 0.6, 1.0, 25.0)]

# fairy lights hung behind the flake: how many, the bulbs' radius and glow, and the box they hang
# in - along the view from the flake, across it and up, in metres
FAIRY = 60
FAIRY_RADIUS = 0.012
FAIRY_GLOW = 30.0
FAIRY_LIGHT = 0.07     # the point light at every bulb, so the bulbs light the ice too
FAIRY_BACK = (0.5, 1.6)
FAIRY_SIDE = 0.7
FAIRY_UP = (-0.6, 0.6)
FAIRY_COLOURS = [0xFFB347, 0xFF4020, 0xFFD27A, 0xFF7A30, 0xFFF2D0]


def icospheres(centres, radius):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t],
                  [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    vertices = np.concatenate([v * radius + c for c in centres])
    faces = np.concatenate([f + 12 * k for k in range(len(centres))])
    return vertices.astype(np.float32), faces.astype(np.uint32)


def frame():
    """Unit vectors along the view, to the right and up."""
    right = np.cross(VIEW, UP)
    right /= np.linalg.norm(right)
    return VIEW, right, np.cross(right, VIEW)


def merge(parts):
    """One mesh of `parts`, which share a material: their vertices moved by their own model
    matrices into one, so the material and its texture are stored once, not once per part."""
    first = parts[0]
    vertices, indices, normals, uvs, base = [], [], [], [], 0
    for part in parts:
        m = np.asarray(part.model_matrix, np.float64)
        v = np.asarray(part.vertices, np.float64) @ m[:3, :3].T + m[:3, 3]
        i = np.asarray(part.indices, np.int64).reshape(-1, 3)
        if np.linalg.det(m[:3, :3]) < 0:
            i = i[:, ::-1]
        vertices.append(v)
        indices.append(i + base)
        base += len(v)
        if len(part.normals):
            n = np.asarray(part.normals, np.float64) @ np.linalg.inv(m[:3, :3])
            normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
        if len(part.uvs):
            uvs.append(np.asarray(part.uvs))
    first.vertices = np.concatenate(vertices).astype(np.float32)
    first.indices = np.concatenate(indices).astype(np.uint32)
    if normals:
        first.normals = np.concatenate(normals).astype(np.float32)
    if uvs:
        first.uvs = np.concatenate(uvs).astype(np.float32)
    first.model_matrix = np.identity(4, np.float32)
    return first


def room():
    """The staircase hall, with its ceiling lamp and its table lamp off: the flake's lights are the
    only ones in the room. The model is 775 parts over a dozen materials, each part with its own
    copy of its texture; merged by material, the page carries every texture once."""
    groups = {}
    for part in k3d.glb(download(ROOM_URL)):
        if part.custom_data.get('gltf_material') in ('PaletteMaterial003', 'LampshadeBSDF'):
            part.emissive = 0
        # parts merge only when nothing but their geometry and placement differs
        key = (part.custom_data.get('gltf_material'), bytes(part.texture or b''),
               len(part.normals) > 0, len(part.uvs) > 0)
        groups.setdefault(key, []).append(part)
    return [merge(parts) for parts in groups.values()]


def snowflake(centre):
    """The flake from snowflake_growth.py, FLAKE_SIZE across, facing the camera."""
    m = np.load(FLAKE)
    v, f = m['vertices'].astype(np.float64), m['faces']
    v -= (v.min(0) + v.max(0)) / 2
    v *= FLAKE_SIZE / np.ptp(v[:, :2], axis=0).max()

    view, right, up = frame()
    tilt = np.radians(FLAKE_TILT)
    normal = -view * np.cos(tilt) + UP * np.sin(tilt)
    normal /= np.linalg.norm(normal)
    x = np.cross(UP, normal)
    x /= np.linalg.norm(x)
    basis = np.stack([x, np.cross(normal, x), normal], 1)
    spin = np.radians(FLAKE_SPIN)
    turn = np.array([[np.cos(spin), -np.sin(spin), 0], [np.sin(spin), np.cos(spin), 0], [0, 0, 1]])
    v = v @ turn.T @ basis.T + centre

    # the scale of the glass's thickness and of the depth it tints over, set by eye
    depth = FLAKE_SIZE / 95
    return k3d.mesh(v.astype(np.float32), f,
                    flat_shading=True,
                    color=0xFFFFFF,
                    roughness=0.0,
                    # ice is 1.31; a diamond's index, for the sparkle of a cut stone, and a little
                    # of its fire: more splits the light into purple smears
                    ior=2.4,
                    dispersion=1.0,
                    transmission=1.0,
                    thickness=depth,
                    attenuation_color=0xFFFFFF,
                    attenuation_distance=25.0 * depth,
                    name='snowflake')


def lights(centre):
    view, right, up = frame()
    for az, el, distance, width, height, intensity in LAMPS + SOFT_BOXES:
        az, el = np.radians(az), np.radians(el)
        direction = np.cos(el) * (np.sin(az) * right - np.cos(az) * view) + np.sin(el) * up
        yield k3d.light('area', position=(centre + direction * distance).astype(np.float32),
                        target=centre.astype(np.float32), width=width, height=height,
                        intensity=intensity, color=0xFFFFFF, visible_to_camera=False)

    rng = np.random.default_rng(7)
    bulbs = {c: [] for c in FAIRY_COLOURS}
    for _ in range(FAIRY):
        back = rng.uniform(*FAIRY_BACK)
        side = rng.uniform(-1, 1) * FAIRY_SIDE
        lift = rng.uniform(*FAIRY_UP)
        colour = FAIRY_COLOURS[rng.integers(len(FAIRY_COLOURS))]
        bulbs[colour].append(centre + view * back + right * side + up * lift)
    for colour, centres in bulbs.items():
        if not centres:
            continue
        v, f = icospheres(centres, FAIRY_RADIUS)
        yield k3d.mesh(v, f, color=0x000000, emissive=colour, emissive_intensity=FAIRY_GLOW,
                       name='fairy lights')
        # the tracer aims its shadow rays at lights, never at glowing meshes: a small point light
        # just in front of every bulb, on the flake's side - inside, the black bulb would shadow it
        for c in centres:
            toward = (centre - c) / np.linalg.norm(centre - c)
            yield k3d.light('point', position=(c + toward * FAIRY_RADIUS * 2.5).astype(np.float32),
                            color=colour, intensity=FAIRY_LIGHT, radius=FAIRY_RADIUS * 0.8,
                            name='fairy bulb')


def scene(samples=SAMPLES, bounces=BOUNCES):
    plot = k3d.plot(renderer='cinematic',
                    environment='neutral',
                    background_color=0x000000,
                    tone_mapping='aces',
                    grid_visible=False,
                    camera_auto_fit=False,
                    colorbar_object_id=0,
                    axes_helper=0,
                    screenshot_scale=1,
                    camera_fov=FOV,
                    # the room is dark but for the lamps
                    lighting=0.05,
                    cinematic_samples=samples,
                    cinematic_bounces=bounces,
                    cinematic_denoise=1.0,
                    cinematic_bokeh_size=BOKEH,
                    cinematic_aperture_blades=6)
    for part in room():
        plot += part
    view, right, up = frame()
    centre = EYE + view * DISTANCE + up * FLAKE_LIFT
    plot += snowflake(centre)
    for light in lights(centre):
        plot += light

    plot.camera = [*EYE, *(EYE + view), *UP]
    plot.cinematic_focus_distance = float(np.dot(centre - EYE, view))
    return plot


def generate():
    plot = scene()
    plot.snapshot_type = 'inline'
    return plot.get_snapshot()
