"""Grows the snowflake of the gallery and writes it as a mesh: snowflake.npz.

    python snowflake_growth.py snowflake.npz

The crystal is the prototypical "snowfake" of J. Gravner and D. Griffeath, "Modeling snow-crystal
growth: A three-dimensional mesoscopic approach", Phys. Rev. E 79, 011601 (2009), section 2 and
Fig. 4: vapour density rho = 0.1, beta01 = 2.5, beta10 = beta20 = beta11 = 2,
beta30 = beta21 = beta31 = 1, kappa = 0.1, mu = 0.001, phi = 0, grown from a hexagon of radius 2
one layer thick until an arm reaches 332 cells. That is about 60000 steps on a lattice of
712 x 712 x 96 cells: under ten minutes on a laptop GPU, through CuPy. The model is a cellular
automaton, so the lattice is the crystal: every cell is ice or it is not.

The mesh is the crystal's terraces. Each column of cells becomes a hexagonal prism from its lowest
to its highest ice, so the basal faces are flat and clear. The outlines of the terraces are then
made straight facets, as on real ice: every outline is cut into runs that head one way, each run
becomes a straight line - along a lattice direction when it is close to one - and its points are
put on it, with the corners where neighbouring lines cross. Only x and y change, and all the
vertices over one point of the plane move together, so the terraces stay flat and the mesh closed.
What is left is the cell staircase on edges that run across the lattice, gone, and the steps the
model really grew, kept. Last, the steps are slanted: the edge of every higher terrace draws back
over it, so a step is a sloped facet that catches the light of the room, not a vertical wall seen
edge-on from the front of the plate.

Needs cupy, numpy, scipy and pyvista.
"""
import sys
import time

import cupy as cp
import numpy as np
import pyvista as pv
import scipy.sparse as sp

# ------------------------------------------------------------------------------------------------
# The model. Lattice T x Z: axial (q, r) triangular layers stacked along z, stored [q][r][z] with z
# fastest. Per cell: a, attached (ice); b, boundary mass (quasi-liquid); d, diffusive mass (vapour).
# beta, kappa and mu are 8-entry tables indexed by 2 * min(nT, 3) + min(nZ, 1), nT the attached
# neighbours in the plane and nZ above and below: beta01 is entry 1, beta10 entry 2 and so on.
# ------------------------------------------------------------------------------------------------

KERNELS = r'''
#define IDX(q, r, z) (((long long)(q) * N + (r)) * Z + (z))
__constant__ int DQ[6] = {0, 0, 1, -1, 1, -1};
__constant__ int DR[6] = {1, -1, 0, 0, -1, 1};

// (1a) diffusion in the plane: the average over the cell and its 6 neighbours, with ice reflecting
extern "C" __global__ void diffuse_plane(const unsigned char* a, const float* d, float* d1,
                                         const int N, const int Z) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)N * N * Z) return;
    int z = i % Z; long long t = i / Z; int r = t % N; int q = t / N;
    if (a[i] || q < 1 || r < 1 || q >= N - 1 || r >= N - 1) { d1[i] = d[i]; return; }
    float self = d[i], acc = self;
    for (int k = 0; k < 6; k++) {
        long long j = IDX(q + DQ[k], r + DR[k], z);
        acc += a[j] ? self : d[j];
    }
    d1[i] = acc / 7.0f;
}

// (1b) and along z, weighted so that diffusion on the scaled lattice is isotropic
extern "C" __global__ void diffuse_z(const unsigned char* a, const float* d1, float* d2,
                                     const int N, const int Z) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)N * N * Z) return;
    int z = i % Z;
    if (a[i]) { d2[i] = d1[i]; return; }
    float self = d1[i];
    float up = (z + 1 < Z) ? (a[i + 1] ? self : d1[i + 1]) : self;
    float dn = (z > 0) ? (a[i - 1] ? self : d1[i - 1]) : self;
    d2[i] = 4.0f / 7.0f * self + 3.0f / 14.0f * (up + dn);
}

// steps ii-iv: freezing, attachment and melting on the boundary of the crystal; past `ring` the
// vapour is held at rho, a reservoir far from the crystal
extern "C" __global__ void local_update(const unsigned char* a, unsigned char* a_out, float* b, float* d,
                                        const float* beta, const float* kappa, const float* mu,
                                        const int N, const int Z, const int ring, const float rho) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)N * N * Z) return;
    int z = i % Z; long long t = i / Z; int r = t % N; int q = t / N;
    int c = N / 2;
    int dq = q - c, dr = r - c;
    if ((abs(dq) + abs(dr) + abs(dq + dr)) / 2 >= ring) { d[i] = rho; a_out[i] = 0; return; }
    if (a[i]) { a_out[i] = 1; return; }
    int nT = 0;
    for (int k = 0; k < 6; k++) nT += a[IDX(q + DQ[k], r + DR[k], z)];
    int nZ = ((z + 1 < Z) ? a[i + 1] : 0) + ((z > 0) ? a[i - 1] : 0);
    if (nT + nZ == 0) { a_out[i] = 0; return; }
    int code = 2 * min(nT, 3) + min(nZ, 1);
    float bb = b[i], dd = d[i];
    float k = kappa[code];          // ii. freezing
    bb += (1.0f - k) * dd;
    dd = k * dd;
    if (bb >= beta[code] || (nT >= 4 && nZ >= 1)) {   // iii. attachment
        b[i] = bb + dd; d[i] = 0.0f; a_out[i] = 1; return;
    }
    float m = mu[code] * bb;        // iv. melting
    b[i] = bb - m; d[i] = dd + m; a_out[i] = 0;
}
'''

KEYS = {'01': 1, '10': 2, '11': 3, '20': 4, '21': 5, '30': 6, '31': 7}

# the paper's prototype, Fig. 4
RHO = 0.1
BETA = {'01': 2.5, '10': 2.0, '20': 2.0, '11': 2.0, '30': 1.0, '21': 1.0, '31': 1.0}
KAPPA = 0.1
MU = 0.001
RADIUS = 350      # the lattice reaches this far from the centre
HEIGHT = 96       # layers
STOP = 332        # grow until an arm reaches this many cells


def table(spec, fill):
    out = np.full(8, fill, np.float32)
    if isinstance(spec, dict):
        for k, v in spec.items():
            out[KEYS[k]] = v
    else:
        out[1:] = spec
    return cp.asarray(out)


class Snowflake:
    def __init__(self, radius=RADIUS, height=HEIGHT, rho=RHO, beta=BETA, kappa=KAPPA, mu=MU):
        mod = cp.RawModule(code=KERNELS, options=('--use_fast_math',))
        self.k_plane = mod.get_function('diffuse_plane')
        self.k_z = mod.get_function('diffuse_z')
        self.k_local = mod.get_function('local_update')

        self.N = n = 2 * radius + 12
        self.Z = height
        self.ring = radius + 3
        self.rho = rho
        q = np.arange(n) - n // 2
        hexd = (np.abs(q)[:, None] + np.abs(q)[None, :] + np.abs(q[:, None] + q[None, :])) // 2
        self.hexd = cp.asarray(hexd)

        # the canonical seed: a hexagon of radius 2, one layer thick, in the middle
        self.a = cp.zeros((n, n, height), cp.uint8)
        self.a[:, :, height // 2] = cp.asarray((hexd <= 2).astype(np.uint8))
        self.a2 = cp.zeros_like(self.a)
        self.b = self.a.astype(cp.float32)
        self.d = cp.where(self.a > 0, 0.0, rho).astype(cp.float32)
        self.d1 = cp.empty_like(self.d)

        self.beta = table(beta, 1.0)
        self.beta[0] = np.inf
        self.kappa = table(kappa, 0.0)
        self.mu = table(mu, 0.0)
        self.t = 0
        self.threads = 256
        self.blocks = (n * n * height + self.threads - 1) // self.threads
        self.maps = self._symmetries()

    def _symmetries(self):
        """Index maps of the 12 symmetries of the hexagon, about the centre."""
        n = self.N
        c = n // 2
        q, r = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing='ij')
        maps = []
        for mirror in (False, True):
            qq, rr = (r, q) if mirror else (q, r)
            for _ in range(6):
                maps.append((cp.asarray(np.clip(qq + c, 0, n - 1)), cp.asarray(np.clip(rr + c, 0, n - 1))))
                qq, rr = -rr, qq + rr
        return maps

    def symmetrize(self):
        """Average the state over the 12 images. Float rounding differs between the lattice
        directions, and the attachment thresholds turn that into branches only one arm has."""
        af = cp.zeros(self.a.shape, cp.float32)
        bs = cp.zeros_like(self.b)
        ds = cp.zeros_like(self.d)
        for mq, mr in self.maps:
            af += self.a[mq, mr]
            bs += self.b[mq, mr]
            ds += self.d[mq, mr]
        k = len(self.maps)
        self.a = (af >= k / 2).astype(cp.uint8)
        self.b = bs / k
        self.d = ds / k

    def step(self):
        n, Z, g, th = np.int32(self.N), np.int32(self.Z), (self.blocks,), (self.threads,)
        self.k_plane(g, th, (self.a, self.d, self.d1, n, Z))
        self.k_z(g, th, (self.a, self.d1, self.d, n, Z))
        self.k_local(g, th, (self.a, self.a2, self.b, self.d, self.beta, self.kappa, self.mu, n, Z,
                             np.int32(self.ring), np.float32(self.rho)))
        self.a, self.a2 = self.a2, self.a
        self.t += 1

    def reach(self):
        col = self.a.any(axis=2)
        return int(self.hexd[col].max())

    def grow(self, stop=STOP, sym_every=50):
        t0 = time.time()
        while True:
            self.step()
            if self.t % sym_every == 0:
                self.symmetrize()
            if self.t % 200 == 0:
                reach = self.reach()
                if self.t % 2000 == 0:
                    print(f'step {self.t}, arm {reach} cells, {time.time() - t0:.0f} s', flush=True)
                if reach >= stop:
                    break
        return cp.asnumpy(self.a).astype(bool)


# ------------------------------------------------------------------------------------------------
# The mesh.
# ------------------------------------------------------------------------------------------------

# axial neighbour directions, in the order the edges of a hexagon run counter-clockwise
DIRS = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]


def hex_corners():
    """Corners of a cell in the frame where neighbours are 1 apart; corner k lies between the
    neighbours in directions k and k + 1."""
    cen = [np.array([dq + dr / 2.0, dr * np.sqrt(3) / 2.0]) for dq, dr in DIRS]
    return np.array([(cen[k] + cen[(k + 1) % 6]) / 3.0 for k in range(6)])


def terraces(a):
    """Every column of cells as a hexagonal prism from its lowest to its highest ice: caps and the
    parts of the walls that no neighbouring column covers."""
    n = a.shape[0]
    c = n // 2
    has = a.any(2)
    zi = np.arange(a.shape[2])
    top = np.where(has, np.where(a, zi, -1).max(2) + 0.5, 0.0)
    bot = np.where(has, np.where(a, zi, 10 ** 6).min(2) - 0.5, 0.0)
    mid = (top[has].max() + bot[has].min()) / 2
    top, bot = top - mid, bot - mid

    q, r = np.nonzero(has)
    x = (q - c) + (r - c) / 2.0
    y = (r - c) * np.sqrt(3) / 2.0
    C = hex_corners()
    m = q.size
    verts, faces, base = [], [], 0
    fan = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]])
    for zz, flip in ((top[q, r], False), (bot[q, r], True)):
        v = np.empty((m, 6, 3))
        v[:, :, 0] = x[:, None] + C[None, :, 0]
        v[:, :, 1] = y[:, None] + C[None, :, 1]
        v[:, :, 2] = zz[:, None]
        f = (base + np.arange(m)[:, None, None] * 6 + fan[None]).reshape(-1, 3)
        verts.append(v.reshape(-1, 3))
        faces.append(f[:, ::-1] if flip else f)
        base += m * 6
    for k, (dq, dr) in enumerate(DIRS):
        qn, rn = q + dq, r + dr
        nh = has[qn, rn]
        ntop = np.where(nh, top[qn, rn], -np.inf)
        nbot = np.where(nh, bot[qn, rn], -np.inf)
        t, b = top[q, r], bot[q, r]
        c0, c1 = C[(k - 1) % 6], C[k]
        for lo, hi in ((np.maximum(b, np.minimum(ntop, t)), t),     # above the neighbour
                       (b, np.minimum(t, np.maximum(nbot, b)))):   # below it
            s = np.nonzero(hi - lo > 1e-6)[0]
            if s.size == 0:
                continue
            p0 = np.stack([x[s] + c0[0], y[s] + c0[1]], 1)
            p1 = np.stack([x[s] + c1[0], y[s] + c1[1]], 1)
            v = np.empty((s.size, 4, 3))
            v[:, 0, :2], v[:, 1, :2], v[:, 2, :2], v[:, 3, :2] = p0, p1, p1, p0
            v[:, 0, 2], v[:, 1, 2] = lo[s], lo[s]
            v[:, 2, 2], v[:, 3, 2] = hi[s], hi[s]
            idx = base + np.arange(s.size)[:, None] * 4
            verts.append(v.reshape(-1, 3))
            faces.append(np.concatenate([idx + np.array([0, 1, 2]), idx + np.array([0, 2, 3])]))
            base += s.size * 4
    return np.concatenate(verts), np.concatenate(faces).astype(np.int64)


def plane_points(v):
    """Every distinct point of the plane the mesh's vertices stand over, and each vertex's point."""
    key = np.round(v[:, :2] * 1e4).astype(np.int64)
    uk, pid = np.unique(key, axis=0, return_inverse=True)
    return uk / 1e4, pid.ravel()


def outline_edges(v, f, pid):
    """The outlines of the terraces, as edges between points of the plane: the edges of the walls,
    the triangles not at one height."""
    wall = (v[f, 2].max(1) - v[f, 2].min(1)) > 1e-6
    e = pid[np.concatenate([f[wall][:, [0, 1]], f[wall][:, [1, 2]], f[wall][:, [2, 0]]])]
    return np.unique(np.sort(e[e[:, 0] != e[:, 1]], 1), axis=0)


def adjacency(edges, n):
    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n)).tocsr()
    A.data[:] = 1
    return A


def straighten(v, f, iterations=40, lam=0.5, mu=-0.53):
    """Slide the outlines of the terraces along themselves (Taubin smoothing in x and y), every
    vertex over one point of the plane by the same amount. Smooth, but not straight: facet() uses it
    only to tell where an outline turns."""
    P, pid = plane_points(v)
    n = len(P)
    A = adjacency(outline_edges(v, f, pid), n)
    deg = np.asarray(A.sum(1)).ravel()
    move = (deg == 2).astype(float)[:, None]   # junctions and the ends of outlines stay put
    deg[deg == 0] = 1
    for _ in range(iterations):
        for w in (lam, mu):
            P = P + w * ((A @ P) / deg[:, None] - P) * move
    out = v.copy()
    out[:, :2] = P[pid]
    return out


def chains(e, n):
    """The outlines as paths of points of the plane: from a junction (or the end of an outline) to
    the next, and the loops that meet none."""
    nb = [[] for _ in range(n)]
    for a, b in e:
        nb[a].append(b)
        nb[b].append(a)
    deg = np.array([len(x) for x in nb])
    walked = set()
    out = []
    for s in np.nonzero((deg != 2) & (deg > 0))[0]:
        for t in nb[s]:
            if (s, t) in walked:
                continue
            path = [s, t]
            walked |= {(s, t), (t, s)}
            while deg[path[-1]] == 2 and path[-1] != s:
                a, b = nb[path[-1]]
                nxt = a if a != path[-2] else b
                walked |= {(path[-1], nxt), (nxt, path[-1])}
                path.append(nxt)
            out.append((np.array(path), False))
    on_path = np.zeros(n, bool)
    for p, _ in out:
        on_path[p] = True
    for s in np.nonzero(deg == 2)[0]:
        if on_path[s]:
            continue
        path = [s, nb[s][0]]
        while path[-1] != s:
            a, b = nb[path[-1]]
            path.append(a if a != path[-2] else b)
        on_path[path] = True
        out.append((np.array(path), True))     # closed: the last point is the first
    return out, deg


def corners(pts, tol):
    """Where a path turns: the points Ramer-Douglas-Peucker keeps at tolerance `tol`."""
    keep = np.zeros(len(pts), bool)
    keep[[0, -1]] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = pts[j] - pts[i]
        length = np.hypot(*d)
        rel = pts[i + 1:j] - pts[i]
        dist = (np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / length if length > 1e-9
                else np.hypot(rel[:, 0], rel[:, 1]))
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return np.nonzero(keep)[0]


def run_line(pts, snap):
    """The line through a run of points: its centroid and direction, the direction turned onto a
    lattice direction (a multiple of 60 degrees), or else onto one between two of them, when it is
    within `snap` degrees of it."""
    c = pts.mean(0)
    d = np.linalg.svd(pts - c)[2][0]
    angle = np.degrees(np.arctan2(d[1], d[0])) % 180
    for step in (60, 30):
        nearest = round(angle / step) * step
        if abs(angle - nearest) < snap:
            a = np.radians(nearest)
            return c, np.array([np.cos(a), np.sin(a)])
    return c, d


def crossing(l1, l2):
    (c1, d1), (c2, d2) = l1, l2
    m = np.array([d1, -d2]).T
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    return c1 + np.linalg.solve(m, c2 - c1)[0] * d1


def facet(v, f, guide, tol=0.6, snap=12.0, shortest=2.0):
    """Put the outlines of the terraces on straight lines. `guide` is the mesh with smoothed outlines
    (straighten): its corners, at tolerance `tol` in cells, cut every outline into runs; a run of
    at least `shortest` cells becomes the line through its points (run_line), the rest keep the
    smoothed shape. A run's points are projected onto its line between the run's two corners, and a
    corner goes where the lines on either side of it cross. Every vertex over one point of the plane
    moves with it."""
    P, pid = plane_points(v)
    S = np.zeros_like(P)
    S[pid] = guide[:, :2]
    out = P.copy()
    paths, deg = chains(outline_edges(v, f, pid), len(P))
    for path, closed in paths:
        if len(path) < 4:
            continue
        cut = corners(S[path], tol)
        runs = list(zip(cut[:-1], cut[1:]))
        lines = [run_line(P[path[a:b + 1]], snap) if np.hypot(*(S[path[b]] - S[path[a]])) >= shortest else None
                 for a, b in runs]
        for k, (a, b) in enumerate(runs):
            inner = path[a + 1:b]
            if lines[k] is None:
                out[inner] = S[inner]
                continue
            c, d = lines[k]
            ends = []
            for j, idx in ((k - 1, a), (k + 1, b)):
                if closed:
                    j %= len(lines)
                x = crossing(lines[k], lines[j]) if 0 <= j < len(lines) and lines[j] is not None else None
                # nearly parallel neighbours cross far away: end the line square to the corner
                if x is None or np.hypot(*(x - S[path[idx]])) > 1.5:
                    x = c + d * np.dot(S[path[idx]] - c, d)
                ends.append(x)
            t = np.sort([np.dot(x - c, d) for x in ends])
            out[inner] = c + np.clip((P[inner] - c) @ d, t[0], t[1])[:, None] * d
            for idx, x in zip((a, b), ends):
                if deg[path[idx]] == 2:     # junctions stay where the outlines meet
                    out[path[idx]] = x
    moved = v.copy()
    moved[:, :2] = out[pid]
    return moved


def relax_inside(v, f, iterations=60):
    """Slide the points of the plane inside the terraces - on no outline - towards the mean of their
    neighbours, so the caps follow the moved outlines without folding."""
    P, pid = plane_points(v)
    n = len(P)
    on = np.zeros(n, bool)
    on[outline_edges(v, f, pid).ravel()] = True
    e = pid[np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])]
    A = adjacency(np.unique(np.sort(e[e[:, 0] != e[:, 1]], 1), axis=0), n)
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    free = (~on).astype(float)[:, None]
    for _ in range(iterations):
        P = P + 0.8 * ((A @ P) / deg[:, None] - P) * free
    out = v.copy()
    out[:, :2] = P[pid]
    return out


def bevel(v, f, slope=0.35, most=0.12):
    """Slant the steps: the edge of every higher terrace draws back over its own terrace, by
    `slope` times the height of the step and at most `most` of a cell, so a step is a sloped facet
    instead of a vertical wall. A vertical wall is seen edge-on from the front of the plate and
    catches no light that way; a sloped one sends the light of the room to the camera."""
    tri = v[f]
    flat = (tri[:, :, 2].max(1) - tri[:, :, 2].min(1)) <= 1e-6
    # every vertex: the direction, in the plane, of the caps it is a corner of
    centroid = tri[:, :, :2].mean(1)
    pull = np.zeros((len(v), 2))
    for k in range(3):
        i = f[flat, k]
        np.add.at(pull, i, centroid[flat] - v[i, :2])
    # every vertex: the tallest wall it ends, and whether it is the end away from the middle plane
    # (the higher terrace on the upper side, the lower one underneath)
    rise = np.zeros(len(v))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ia, ib = f[~flat, a], f[~flat, b]
        vertical = np.linalg.norm(v[ia, :2] - v[ib, :2], axis=1) < 1e-6
        ia, ib = ia[vertical], ib[vertical]
        h = np.abs(v[ia, 2] - v[ib, 2])
        outer_a = np.abs(v[ia, 2]) > np.abs(v[ib, 2])
        np.maximum.at(rise, np.where(outer_a, ia, ib), h)
    length = np.linalg.norm(pull, axis=1)
    move = (rise > 0) & (length > 1e-9)
    out = v.copy()
    shift = np.minimum(slope * rise[move], most)
    out[move, :2] += pull[move] / length[move, None] * shift[:, None]
    return out


def mesh(a):
    v, f = terraces(a)
    v = relax_inside(facet(v, f, straighten(v, f)), f)
    m = pv.PolyData(v.astype(np.float32), np.hstack([np.full((len(f), 1), 3), f]).ravel()).clean(tolerance=1e-4)
    f = m.faces.reshape(-1, 4)[:, 1:]
    m = pv.PolyData(bevel(np.asarray(m.points, np.float64), f).astype(np.float32), m.faces)
    # the terraces are flat, so they collapse to a few triangles each; the edges stay
    m = m.decimate_pro(0.9, feature_angle=10, preserve_topology=True, splitting=False,
                       boundary_vertex_deletion=False)
    return np.asarray(m.points, np.float32), m.faces.reshape(-1, 4)[:, 1:].astype(np.uint32)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'snowflake.npz'
    crystal = Snowflake().grow()
    print(f'{int(crystal.sum())} cells of ice in {np.count_nonzero(crystal.any((0, 1)))} layers')
    vertices, faces = mesh(crystal)
    print(f'{len(vertices)} vertices, {len(faces)} triangles')
    np.savez_compressed(out, vertices=vertices, faces=faces)
