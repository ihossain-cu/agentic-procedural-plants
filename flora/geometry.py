"""Plant geometry in plain Python (no Blender required).

Turns a plant payload (PlantSpec.payload()) into one merged mesh: vertices,
faces and a material index per face. Runs inside Blender (blender/build_plant.py
writes the mesh) and in ordinary Python (tests, previews, measurements).

Growth model
------------
* Trunk(s): a polyline from the ground, with lean and random kinks, tapering.
* Branch level 1 grows from the trunk between the crown base and the top. Its
  length follows a crown-shape function of height (Weber & Penn style), scaled
  so the horizontal reach matches the requested crown width.
* Levels 2-3 grow from their parent with a length ratio; every branch can bend
  (curve) and droop or rise (gravitropism).
* Foliage sits on the outermost branches: broad leaves (diamond cards), needle
  sprays (crossed cards) or palm fronds (arched strips).
* Detail "lowpoly" keeps the trunk and main branches and replaces foliage with a
  few crown clumps, for districts with thousands of plants.

Coordinates: z up, the plant's base at the origin. Standard library only:
Blender's Python has no pydantic or numpy.
"""

import math
import random

from .season import seasonal

MATERIALS = ("bark", "leaf", "leaf_alt")   # every plant has these; "flower" and "fruit" follow when used
Z = (0.0, 0.0, 1.0)

# Broad-leaf outlines (leaves.shape): the left half from base to tip as (along, half-width), in units of
# the card's length; the right half mirrors it. null / "diamond" is the original four-corner card.
LEAF_OUTLINES = {
    "ovate": ((0.1, 0.16), (0.3, 0.3), (0.55, 0.3), (0.8, 0.18)),
    "lanceolate": ((0.12, 0.09), (0.4, 0.14), (0.7, 0.1), (0.9, 0.04)),
    "lobed": ((0.08, 0.12), (0.2, 0.26), (0.3, 0.16), (0.44, 0.32), (0.55, 0.18), (0.68, 0.3), (0.8, 0.14),
              (0.9, 0.16)),
    "palmate": ((0.1, 0.12), (0.28, 0.46), (0.36, 0.2), (0.7, 0.38), (0.62, 0.12)),
}


# ------------------------------------------------------------------ vectors
def add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def mul(a, k): return (a[0] * k, a[1] * k, a[2] * k)
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def length(a): return math.sqrt(dot(a, a))


def norm(a):
    n = length(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else (0.0, 0.0, 1.0)


def rotate(v, axis, ang):
    """Rodrigues rotation of v about a unit axis by ang radians (right-hand rule)."""
    c, s = math.cos(ang), math.sin(ang)
    return add(add(mul(v, c), mul(cross(axis, v), s)), mul(axis, dot(axis, v) * (1 - c)))


def perp(v):
    """A unit vector perpendicular to v, chosen stably."""
    ref = (1.0, 0.0, 0.0) if abs(v[0]) < 0.9 else (0.0, 1.0, 0.0)
    return norm(cross(v, ref))


def _newell(points):
    nx = ny = nz = 0.0
    for k, (x1, y1, z1) in enumerate(points):
        x2, y2, z2 = points[(k + 1) % len(points)]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return nx, ny, nz


def planar_uv(pts):
    """A face projected onto its own plane, in metres: u horizontal, v up the face (plan x, y if level)."""
    nx, ny, nz = _newell(pts)
    n = math.sqrt(nx * nx + ny * ny + nz * nz)
    h = math.hypot(nx, ny)
    if n < 1e-12 or h < 1e-6 * n:
        return [[p[0], p[1]] for p in pts]
    tx, ty = -ny / h, nx / h
    ux, uy, uz = nx / n, ny / n, nz / n
    bx, by, bz = -uz * ty, uz * tx, ux * ty - uy * tx
    return [[x * tx + y * ty, x * bx + y * by + z * bz] for x, y, z in pts]


# ------------------------------------------------------------- crown shapes
def shape_ratio(shape, r):
    """Relative branch length at crown position r (1 = crown base, 0 = top). Weber & Penn shapes."""
    r = min(max(r, 0.0), 1.0)
    if shape == "conical":
        return 0.2 + 0.8 * r
    if shape == "spherical":
        return 0.2 + 0.8 * math.sin(math.pi * r)
    if shape == "hemispherical":
        return 0.2 + 0.8 * math.sin(0.5 * math.pi * r)
    if shape == "columnar":
        return 1.0
    if shape == "tapered_columnar":
        return 0.5 + 0.5 * r
    if shape == "flame":
        return max(r / 0.7, 0.05) if r <= 0.7 else (1.0 - r) / 0.3
    if shape == "inverse_conical":
        return 1.0 - 0.8 * r
    raise ValueError(f"unknown crown shape {shape!r}")


# ------------------------------------------------------------------ geometry
class Geometry:
    """One mesh: vertices, faces, per-face materials, and primitive ranges by kind."""

    def __init__(self, uvs=False):
        self.verts = []
        self.faces = []
        self.face_materials = []
        self.uvs = [] if uvs else None   # with uvs=True: one [u, v] per face corner, parallel to faces
        self.parts = []  # (kind, first_vert, end_vert, first_face, end_face); kind: tube | blob | card
        self.roles = list(MATERIALS)   # material roles by face_materials index; extra roles appended on first use

    def mat(self, role):
        if role not in self.roles:
            self.roles.append(role)
        return self.roles.index(role)

    def _begin(self):
        return len(self.verts), len(self.faces)

    def _end(self, kind, start):
        self.parts.append((kind, start[0], len(self.verts), start[1], len(self.faces)))

    def tube(self, points, radii, sides, mat, cap_base=False, cap_tip=True):
        """Tapered tube along a polyline, with parallel-transport frames (no twisting)."""
        if len(points) < 2:
            return
        start = self._begin()
        n = len(points)
        tangents = [norm(sub(points[min(i + 1, n - 1)], points[max(i - 1, 0)])) for i in range(n)]
        normal = perp(tangents[0])
        rings = []
        for i, (p, r, t) in enumerate(zip(points, radii, tangents)):
            normal = norm(sub(normal, mul(t, dot(normal, t))))  # transport the frame along the curve
            binormal = cross(t, normal)
            base = len(self.verts)
            for j in range(sides):
                a = 2 * math.pi * j / sides
                self.verts.append(add(p, add(mul(normal, r * math.cos(a)), mul(binormal, r * math.sin(a)))))
            rings.append(base)
        m = self.mat(mat)
        uv = self.uvs
        if uv is not None:      # bark: u around the stem (metres of the base circumference), v along it
            circ = 2 * math.pi * radii[0]
            us = [circ * j / sides for j in range(sides + 1)]
            vs = [0.0]
            for i in range(1, n):
                vs.append(vs[-1] + length(sub(points[i], points[i - 1])))
        for i in range(n - 1):
            a, b = rings[i], rings[i + 1]
            for j in range(sides):
                k = (j + 1) % sides
                self.faces.append((a + j, a + k, b + k, b + j))
                self.face_materials.append(m)
                if uv is not None:
                    uv.append([[us[j], vs[i]], [us[j + 1], vs[i]], [us[j + 1], vs[i + 1]], [us[j], vs[i + 1]]])
        if cap_tip:
            tip = len(self.verts)
            self.verts.append(add(points[-1], mul(tangents[-1], radii[-1])))
            last = rings[-1]
            for j in range(sides):
                self.faces.append((last + j, last + (j + 1) % sides, tip))
                self.face_materials.append(m)
                if uv is not None:
                    uv.append([[us[j], vs[-1]], [us[j + 1], vs[-1]], [(us[j] + us[j + 1]) / 2, vs[-1] + radii[-1]]])
        if cap_base:
            self.faces.append(tuple(rings[0] + j for j in reversed(range(sides))))
            self.face_materials.append(m)
            if uv is not None:   # the cut end: a disc in its own plane
                r0 = radii[0]
                uv.append([[r0 * math.cos(2 * math.pi * j / sides), r0 * math.sin(2 * math.pi * j / sides)]
                           for j in reversed(range(sides))])
        self._end("tube", start)

    def blob(self, center, radii, mat, up=Z):
        """Low-poly ellipsoid (icosahedron) for crown clumps; radii = (horizontal, horizontal, vertical)."""
        start = self._begin()
        t = (1 + math.sqrt(5)) / 2
        raw = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
               (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
        faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                 (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                 (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        base = len(self.verts)
        for v in raw:
            u = norm(v)
            self.verts.append(add(center, (u[0] * radii[0], u[1] * radii[1], u[2] * radii[2])))
        m = self.mat(mat)
        for f in faces:
            pts = [self.verts[base + i] for i in f]
            nrm = _newell(pts)
            fc = [sum(p[k] for p in pts) / 3 for k in range(3)]
            out = sum(nrm[k] * (fc[k] - center[k]) for k in range(3)) >= 0
            face = tuple(base + i for i in (f if out else tuple(reversed(f))))
            self.faces.append(face)
            self.face_materials.append(m)
            if self.uvs is not None:
                self.uvs.append(planar_uv([self.verts[i] for i in face]))
        self._end("blob", start)

    def box(self, center, half, mat):
        """Axis-aligned box (6 quads, outward) for low-poly hedges."""
        start = self._begin()
        base = len(self.verts)
        cx, cy, cz = center
        hx, hy, hz = half
        for k in range(8):
            self.verts.append((cx + (hx if k & 1 else -hx), cy + (hy if k & 2 else -hy), cz + (hz if k & 4 else -hz)))
        m = self.mat(mat)
        for f in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
            face = tuple(base + i for i in f)
            self.faces.append(face)
            self.face_materials.append(m)
            if self.uvs is not None:
                self.uvs.append(planar_uv([self.verts[i] for i in face]))
        self._end("blob", start)

    def prism(self, profile, x0, x1, mat):
        """A prism along x from x0 to x1 over a convex (y, z) profile given counter-clockwise seen from +x:
        side quads and two end caps, all outward."""
        start = self._begin()
        base = len(self.verts)
        n = len(profile)
        self.verts += [(x0, y, z) for y, z in profile] + [(x1, y, z) for y, z in profile]
        m = self.mat(mat)
        faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        faces += [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
        for f in faces:
            face = tuple(base + i for i in f)
            self.faces.append(face)
            self.face_materials.append(m)
            if self.uvs is not None:
                self.uvs.append(planar_uv([self.verts[i] for i in face]))
        self._end("blob", start)

    def octa(self, center, r, mat):
        """Octahedron (8 faces) for fruit."""
        start = self._begin()
        base = len(self.verts)
        cx, cy, cz = center
        self.verts += [(cx + r, cy, cz), (cx - r, cy, cz), (cx, cy + r, cz), (cx, cy - r, cz), (cx, cy, cz + r),
                       (cx, cy, cz - r)]
        m = self.mat(mat)
        for a, b in ((0, 2), (2, 1), (1, 3), (3, 0)):
            for f in ((a, b, 4), (b, a, 5)):
                face = tuple(base + i for i in f)
                self.faces.append(face)
                self.face_materials.append(m)
                if self.uvs is not None:
                    self.uvs.append(planar_uv([self.verts[i] for i in face]))
        self._end("blob", start)

    def card(self, pts, mat, uv=None):
        """A flat, one-sided polygon (leaf, needle spray, frond strip). Blender renders both sides.
        uv: the card's own 0-1 coordinates per corner (v from base to tip); planar in metres if None."""
        start = self._begin()
        base = len(self.verts)
        self.verts += [tuple(p) for p in pts]
        self.faces.append(tuple(range(base, base + len(pts))))
        self.face_materials.append(self.mat(mat))
        if self.uvs is not None:
            self.uvs.append([list(c) for c in uv] if uv is not None else planar_uv([tuple(p) for p in pts]))
        self._end("card", start)

    # -- queries
    def bbox(self, placement=None):
        pts = self.verts if placement is None else [transform_point(v, placement) for v in self.verts]
        xs, ys, zs = zip(*pts)
        return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)

    def counts(self):
        out = {"tube": 0, "blob": 0, "card": 0}
        for kind, *_ in self.parts:
            out[kind] += 1
        return out


def transform_point(v, placement):
    x, y, z = v
    a = math.radians(placement.get("rotation_deg", 0.0))
    s = placement.get("scale", 1.0)
    ca, sa = math.cos(a), math.sin(a)
    return (placement.get("x", 0.0) + s * (ca * x - sa * y), placement.get("y", 0.0) + s * (sa * x + ca * y), s * z)


# ------------------------------------------------------------------- growth
class Stem:
    __slots__ = ("points", "radii", "level", "length", "children")

    def __init__(self, points, radii, level, length):
        self.points, self.radii, self.level, self.length = points, radii, level, length
        self.children = []

    def at(self, t):
        """Point, tangent and radius at fraction t of the stem's length."""
        n = len(self.points) - 1
        f = min(max(t, 0.0), 1.0) * n
        i = min(int(f), n - 1)
        u = f - i
        p = add(mul(self.points[i], 1 - u), mul(self.points[i + 1], u))
        d = norm(sub(self.points[i + 1], self.points[i]))
        r = self.radii[i] * (1 - u) + self.radii[i + 1] * u
        return p, d, r


def _grow(start, direction, total, segments, curve_deg, gravitropism, wobble_deg, rng, r0, r1, z_max=math.inf):
    """Grow a polyline: per segment, bend by curve (towards the vertical plane), drift with
    gravitropism, and kink randomly by wobble. Growth stops at the ground and at z_max (the plant's
    height), so drooping branches never pass through the ground and no branch overshoots the crown."""
    pts, radii = [start], [r0]
    d = norm(direction)
    seg = total / segments
    bend = math.radians(curve_deg) / segments
    p = start
    for i in range(segments):
        if wobble_deg:
            d = norm(rotate(d, perp(d) if rng is None else rotate(perp(d), d, rng.uniform(0, 2 * math.pi)),
                            math.radians(rng.uniform(-wobble_deg, wobble_deg)) if rng else 0.0))
        if bend:
            axis = cross(d, Z)
            if length(axis) > 1e-6:
                d = norm(rotate(d, norm(axis), bend))
        if gravitropism:
            d = norm(add(d, mul(Z, gravitropism * 0.35)))
        nxt = add(p, mul(d, seg))
        if nxt[2] < 0.05 or nxt[2] > z_max:
            limit = 0.05 if nxt[2] < 0.05 else z_max
            f = (limit - p[2]) / (nxt[2] - p[2]) if nxt[2] != p[2] else 0.0
            if f > 0.05:  # keep the part of the segment inside the bounds, then stop
                pts.append(add(p, mul(sub(nxt, p), f)))
                radii.append(r0 + (r1 - r0) * (i + f) / segments)
            break
        p = nxt
        pts.append(p)
        radii.append(r0 + (r1 - r0) * (i + 1) / segments)
    if len(pts) == 1:  # could not grow at all: a stub so the stem still has a direction
        pts.append(add(start, mul(norm(direction), min(seg, 0.05))))
        radii.append(r1)
    return pts, radii


def _child_direction(parent_dir, azimuth, down_deg):
    axis = rotate(perp(parent_dir), parent_dir, azimuth)
    return norm(rotate(parent_dir, axis, math.radians(down_deg)))


def grow_skeleton(spec, rng, reach_scale=1.0, z_max=None):
    """All stems of a plant (trunks first, then each branch level). reach_scale multiplies the
    level-1 branch reach; build_plant calibrates it so the crown width matches the spec."""
    H = spec["height"]
    arche = spec["archetype"]
    crown_base = spec["trunk_ratio"] * H
    crown_radius = spec["crown_width_ratio"] * H / 2 * reach_scale
    r_base = spec["trunk_radius"]
    z_max = H if z_max is None else z_max
    stems_out = []
    trunks = []
    n_stems = spec["stems"]
    hedge_len = spec["hedge"]["length"] if arche == "hedge" else 0.0
    if arche == "hedge":     # shrubs planted every 45 cm along the hedge
        n_stems = max(2, round(hedge_len / 0.45))
    lean = math.radians(spec["trunk_lean"])
    lean_az = rng.uniform(0, 2 * math.pi)
    stem_scale = [1.0] * n_stems
    for s in range(n_stems):
        if arche == "bamboo":   # culms rise nearly straight from a clump, of varied heights
            az = rng.uniform(0, 2 * math.pi)
            rr = math.sqrt(rng.random()) * 0.3 * spec["crown_width_ratio"] * H / 2
            start = (math.cos(az) * rr, math.sin(az) * rr, 0.0)
            tilt = rng.uniform(0.0, 1.0) * math.radians(7)
            stem_scale[s] = rng.uniform(0.75, 1.0)
        elif arche == "hedge":  # a row along x, leaning a little to either side
            D = spec["crown_width_ratio"] * H
            start = (-hedge_len / 2 + (s + 0.5) * hedge_len / n_stems + rng.uniform(-0.1, 0.1),
                     rng.uniform(-0.15, 0.15) * D, 0.0)
            az = math.pi / 2 if rng.random() < 0.5 else -math.pi / 2
            tilt = rng.uniform(0.0, 0.25)
        elif n_stems > 1:  # shrubs and multi-stem trees fan out from the base, within half the crown radius
            az = 2 * math.pi * s / n_stems + rng.uniform(-0.3, 0.3)
            stem_len = H * (0.85 if arche == "shrub" else 0.97)
            max_tilt = math.asin(min(max(0.5 * spec["crown_width_ratio"] * H / 2 / stem_len, 0.05), 0.6))
            tilt = rng.uniform(0.5, 1.0) * max_tilt
            start = (math.cos(az) * r_base * 2, math.sin(az) * r_base * 2, 0.0)
        else:
            az, tilt, start = lean_az, lean, (0.0, 0.0, 0.0)
        d0 = (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt))
        L = H * (0.97 if arche in ("broadleaf", "conifer", "bamboo") else 0.85 if arche in ("shrub", "hedge")
                 else spec["trunk_ratio"]) * stem_scale[s]
        L /= max(d0[2], 0.5)
        segs = max(6, min(16, int(L / 1.0)))
        r_top = r_base * (1 - spec["trunk_taper"]) + 0.01 * r_base
        pts, radii = _grow(start, d0, L, segs, 0.0, 0.0, spec["trunk_wobble"] / math.sqrt(segs), rng, r_base, r_top,
                           z_max=z_max)
        trunk = Stem(pts, radii, 0, L)
        trunks.append(trunk)
        stems_out.append(trunk)

    parents = trunks
    for lvl, level in enumerate(spec["levels"], start=1):
        nxt = []
        for parent in parents:
            n = level["children"]
            if n == 0:
                continue
            if lvl == 1:
                z0 = crown_base
                t_lo = min(max(z0 / max(parent.points[-1][2], 1e-6), 0.02), 0.95)
                t_hi = 0.97
            else:
                t_lo, t_hi = 0.25, 0.95
            phase = rng.uniform(0, 2 * math.pi)
            for k in range(n):
                t = t_lo + (t_hi - t_lo) * (k + 0.5) / n + rng.uniform(-0.3, 0.3) * (t_hi - t_lo) / n
                p, pdir, pr = parent.at(t)
                az = phase + math.radians(spec["phyllotaxis"]) * k + rng.uniform(-0.25, 0.25)
                down = level["down_angle"] + rng.uniform(-level["down_angle_var"], level["down_angle_var"])
                d = _child_direction(pdir, az, down)
                if lvl == 1:
                    crown_len = max(H - crown_base, 1e-6)
                    r = (H - p[2]) / crown_len   # 1 at the crown base, 0 at the top
                    reach = crown_radius * shape_ratio(spec["crown_shape"], r)
                    horiz = max(math.sqrt(d[0] ** 2 + d[1] ** 2), 0.35)
                    L = reach / horiz
                else:
                    L = parent.length * level["length_ratio"] * (1.15 - 0.6 * t)
                L *= rng.uniform(0.85, 1.15)
                if L < 0.02:
                    continue
                r0 = max(min(pr * 0.8, r_base * (L / max(H, 1e-6)) ** 1.2 * 1.6), 0.004)
                pts, radii = _grow(p, d, L, level["segments"], level["curve"], spec["gravitropism"],
                                   3.0, rng, r0, r0 * 0.3, z_max=z_max)
                L = sum(length(sub(pts[i + 1], pts[i])) for i in range(len(pts) - 1))
                child = Stem(pts, radii, lvl, L)
                parent.children.append(child)
                stems_out.append(child)
                nxt.append(child)
        parents = nxt
    return stems_out


# ------------------------------------------------------------------ foliage
def _leaf(g, p, d, size, rng, mat, shape=None):
    """Leaf card at p, roughly along direction d, randomly rolled: a diamond, or a leaf outline
    (LEAF_OUTLINES) with the same placement. Returns the card's outer end."""
    side = rotate(perp(d), d, rng.uniform(0, 2 * math.pi))
    along = norm(add(d, mul(side, 0.6)))
    w = cross(along, side)
    a = p
    tip = add(p, mul(along, size))
    outline = LEAF_OUTLINES.get(shape)
    if outline is None:
        mid = add(p, mul(along, size * 0.45))
        left, right = add(mid, mul(w, size * 0.3)), sub(mid, mul(w, size * 0.3))
        g.card([a, left, tip, right], mat, ((0.5, 0.0), (0.0, 0.45), (0.5, 1.0), (1.0, 0.45)))
        return tip
    pts, uv = [a], [(0.5, 0.0)]
    for t, h in outline:
        pts.append(add(add(p, mul(along, size * t)), mul(w, size * h)))
        uv.append((0.5 - h, t))
    pts.append(tip)
    uv.append((0.5, 1.0))
    for t, h in reversed(outline):
        pts.append(sub(add(p, mul(along, size * t)), mul(w, size * h)))
        uv.append((0.5 + h, t))
    g.card(pts, mat, uv)
    return tip


def _flower(g, c, d, radius, rng):
    """A five-petalled star card centred at c, facing roughly along d (outwards)."""
    u = rotate(perp(d), d, rng.uniform(0, 2 * math.pi))
    v = cross(norm(d), u)
    pts, uv = [], []
    for k in range(10):
        a = math.pi * k / 5
        r = 1.0 if k % 2 == 0 else 0.45
        x, y = r * math.cos(a), r * math.sin(a)
        pts.append(add(c, add(mul(u, radius * x), mul(v, radius * y))))
        uv.append((0.5 + 0.5 * x, 0.5 + 0.5 * y))
    g.card(pts, "flower", uv)


def _needles(g, p, d, size, rng, mat):
    """Needle spray: two crossed narrow cards along the twig."""
    side = rotate(perp(d), d, rng.uniform(0, math.pi))
    up = cross(d, side)
    for v in (side, up):
        a, b = add(p, mul(v, size * 0.3)), sub(p, mul(v, size * 0.3))
        g.card([b, a, add(a, mul(d, size)), add(b, mul(d, size))], mat, ((0, 0), (1, 0), (1, 1), (0, 1)))


def _frond(g, top, azimuth, size, spec, rng, mat, segments):
    """Palm frond: an arched strip that rises then droops, widest in the middle."""
    elev0 = math.radians(rng.uniform(25, 55))
    droop = math.radians(rng.uniform(70, 110))
    seg = size / segments
    p, spine = top, [top]
    for i in range(segments):
        e = elev0 - droop * (i + 0.5) / segments
        d = (math.cos(e) * math.cos(azimuth), math.cos(e) * math.sin(azimuth), math.sin(e))
        p = add(p, mul(d, seg))
        spine.append(p)
    side = (-math.sin(azimuth), math.cos(azimuth), 0.0)
    for i in range(segments):
        t0, t1 = i / segments, (i + 1) / segments
        w0, w1 = size * 0.16 * math.sin(math.pi * t0) + 0.02, size * 0.16 * math.sin(math.pi * t1) + 0.02
        a, b = spine[i], spine[i + 1]
        for s in (1, -1):  # two halves, slightly folded downwards (V shape)
            fold = (0.0, 0.0, -0.25)
            oa = add(a, mul(add(mul(side, s), fold), w0))
            ob = add(b, mul(add(mul(side, s), fold), w1))
            if s > 0:
                g.card([a, b, ob, oa], mat, ((0.5, t0), (0.5, t1), (1.0, t1), (1.0, t0)))
            else:
                g.card([a, oa, ob, b], mat, ((0.5, t0), (0.0, t0), (0.0, t1), (0.5, t1)))


def _foliage_material(rng, spec):
    return "leaf_alt" if rng.random() < spec["leaves"]["alt_fraction"] else "leaf"


def _skeleton_width(stems):
    xs = [p[0] for s in stems for p in s.points]
    ys = [p[1] for s in stems for p in s.points]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def _foliage_margin(spec):
    """How far foliage reaches beyond the branch tips (m), for width and height calibration."""
    lv = spec["leaves"]
    if spec.get("detail", "full") == "lowpoly":
        return 0.12 * spec["crown_width_ratio"] * spec["height"]
    return lv["size"] * (4.0 * 0.9 if lv["type"] == "broad" else 0.8)


def calibrated_skeleton(spec):
    """Grow the skeleton so the finished plant's width and height match the spec: grow, measure the
    branch width plus the foliage margin, rescale the branch reach, and regrow (same seed)."""
    H = spec["height"]
    margin = _foliage_margin(spec) if spec["leaves"]["density"] > 0 else 0.0
    z_max = max(H - 0.6 * margin, 0.5 * H)
    if spec["archetype"] == "palm":  # palm width comes from the fronds, not branches
        return grow_skeleton(spec, random.Random(spec["seed"]), 1.0, z_max)
    if spec["archetype"] == "hedge":  # hedges are clipped to their box instead
        return grow_skeleton(spec, random.Random(spec["seed"]), 1.0, H)
    target = spec["crown_width_ratio"] * H
    scale = 1.0
    for _ in range(3):
        stems = grow_skeleton(spec, random.Random(spec["seed"]), scale, z_max)
        width = _skeleton_width(stems) + 2 * 0.6 * margin
        if abs(width - target) < 0.03 * target:
            break
        scale *= min(max(target / max(width, 1e-6), 0.4), 2.5)
    return grow_skeleton(spec, random.Random(spec["seed"]), scale, z_max)


LOWPOLY_FRUIT_MAX = 40     # fruit per low-poly plant: 320 faces at most


# ------------------------------------------------------------------ grasses and hedges
def _grass(g, spec, low):
    """A tuft of arching blades from one point, scaled to the spec's height and width; flowers become
    plumes on stalks (pampas). Blade width is leaves.size; gravitropism < 0 makes the blades arch over."""
    rng = random.Random(spec["seed"])
    H, W = spec["height"], spec["crown_width_ratio"] * spec["height"]
    lv, fl = spec["leaves"], spec.get("flowers")
    n = max(5, round((6 + 18 * lv["density"]) if low else (20 + 100 * lv["density"])))
    segs = 2 if low else 5
    droop = 0.5 + 1.4 * max(0.0, -spec["gravitropism"])
    blades = []
    for _ in range(n):
        az = rng.uniform(0, 2 * math.pi)
        r0 = math.sqrt(rng.random()) * 0.06
        p = (r0 * math.cos(az), r0 * math.sin(az), 0.0)
        th0, lb = rng.uniform(0.05, 0.6), rng.uniform(0.6, 1.0)
        pts = [p]
        for i in range(segs):
            th = th0 + droop * lb * ((i + 0.5) / segs) ** 1.5
            p = add(p, mul((math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), math.cos(th)), lb / segs))
            pts.append(p)
        blades.append((pts, az, _foliage_material(rng, spec)))
    # scale to the spec: blades fill the height (three quarters of it below plumes) and the width
    top = (0.75 if fl else 1.0) * H
    zmax = max(q[2] for pts, _, _ in blades for q in pts)
    reach = max(max(abs(q[0]), abs(q[1])) for pts, _, _ in blades for q in pts)
    sz, sxy = top / max(zmax, 1e-6), W / 2 / max(reach, 1e-6)
    w0 = lv["size"] * (3.0 if low else 1.0)
    for pts, az, mat in blades:
        pts = [(q[0] * sxy, q[1] * sxy, max(q[2] * sz, 0.0 if k == 0 else 0.02)) for k, q in enumerate(pts)]
        side = (-math.sin(az), math.cos(az), 0.0)
        for i in range(segs):
            t0, t1 = i / segs, (i + 1) / segs
            a, b = pts[i], pts[i + 1]
            wa, wb = w0 * (1 - t0) / 2, w0 * (1 - t1) / 2
            if i == segs - 1:
                g.card([sub(a, mul(side, wa)), add(a, mul(side, wa)), b], mat, ((0, t0), (1, t0), (0.5, 1.0)))
            else:
                g.card([sub(a, mul(side, wa)), add(a, mul(side, wa)), add(b, mul(side, wb)), sub(b, mul(side, wb))], mat,
                       ((0, t0), (1, t0), (1, t1), (0, t1)))
    stats = {"stems": 0, "leaves": n, "clumps": 0, "fronds": 0}
    if fl:
        stats["flowers"] = 0
        rz = fl["size"] * 2.2
        frng = random.Random(spec["seed"] * 7919 + 2)
        for _ in range(max(1, round(fl["density"] * n * (0.6 if low else 0.25)))):
            az, tilt = frng.uniform(0, 2 * math.pi), frng.uniform(0.0, 0.25)
            ztop = H * frng.uniform(0.9, 1.0) - 2 * rz
            d = (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt))
            tip = mul(d, ztop / d[2])
            g.tube([(0.0, 0.0, 0.0), mul(tip, 0.5), tip], [0.008, 0.006, 0.004], 3, "bark", cap_tip=False)
            g.blob(add(tip, mul(d, rz)), (fl["size"] * 0.5, fl["size"] * 0.5, rz), "flower", up=d)
            stats["flowers"] += 1
    return g, stats


def _hedge_clip(spec):
    """clip(p, margin): p moved inside the hedge's clipped shape, `margin` in from its faces. Box: flat sides
    and top. Rounded: a half-round top as wide as the hedge."""
    H, D = spec["height"], spec["crown_width_ratio"] * spec["height"]
    L = spec["hedge"]["length"]
    rounded = spec["hedge"]["profile"] == "rounded"
    R = min(D / 2, H / 2)
    zc = H - R

    def clip(p, margin):
        m = min(margin, 0.45 * min(D, H))
        x = min(max(p[0], -L / 2 + m), L / 2 - m)
        y = min(max(p[1], -D / 2 + m), D / 2 - m)
        z = min(max(p[2], 0.02), H - m)
        if rounded and z > zc:
            dy, dz = y / max(R - m, 1e-6) * R, z - zc
            r = math.hypot(dy, dz)
            if r > R - m:
                k = (R - m) / r
                y, z = y * k, zc + dz * k
        return (x, y, z)
    return clip


def _hedge_profile(spec, jy=1.0, jz=1.0, inset=0.0):
    """The hedge's cross-section (y, z), counter-clockwise from +x: a rectangle, or with a half-round top."""
    H, D = spec["height"] * jz - inset, spec["crown_width_ratio"] * spec["height"] * jy / 2 - inset
    if spec["hedge"]["profile"] != "rounded":
        return [(-D, 0.0), (D, 0.0), (D, H), (-D, H)]
    R = min(D, H / 2)
    zc = H - R
    arc = [(R * math.cos(math.pi * k / 6) * D / R, zc + R * math.sin(math.pi * k / 6)) for k in range(7)]
    return [(-D, 0.0), (D, 0.0)] + arc[:-1] + [(-D, zc)][:0] + [arc[-1]]


def _hedge_shell(g, spec, size, stats):
    """The clipped face of a full-detail hedge: leaf cards spread over its sides, top and ends, lying
    roughly along the surface, so it reads as a solid clipped hedge rather than a row of shrubs."""
    rng = random.Random(spec["seed"] * 7919 + 4)
    lv = spec["leaves"]
    L = spec["hedge"]["length"]
    prof = _hedge_profile(spec, inset=0.6 * size)
    edges = [(prof[i], prof[(i + 1) % len(prof)]) for i in range(1, len(prof))]   # all but the bottom
    lens = [math.dist(a, b) for a, b in edges]
    per = sum(lens)
    n_sides = int(lv["density"] * per * L / (size * size * 0.3))
    ymin, ymax = prof[0][0], prof[1][0]
    zmax = max(z for _, z in prof)
    n_ends = int(lv["density"] * 2 * (ymax - ymin) * zmax / (size * size * 0.3))
    for k in range(n_sides + n_ends):
        if k < n_sides:      # sides and top
            u = rng.uniform(0, per)
            for (a, b), le in zip(edges, lens):
                if u <= le:
                    break
                u -= le
            f = u / max(le, 1e-9)
            y, z = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
            nrm = norm((0.0, b[1] - a[1], -(b[0] - a[0])))    # outward normal of a counter-clockwise edge
            p = (rng.uniform(-L / 2, L / 2), y, max(z, size))
        else:                # the two ends
            sx = 1.0 if rng.random() < 0.5 else -1.0
            y, z = rng.uniform(ymin, ymax), rng.uniform(size, zmax)
            if not _inside(prof, y, z):
                continue
            nrm, p = (sx, 0.0, 0.0), (sx * (L / 2 - 0.6 * size), y, z)
        tangent = rotate(perp(nrm), nrm, rng.uniform(0, 2 * math.pi))
        _leaf(g, p, norm(add(tangent, mul(nrm, 0.35))), size * rng.uniform(0.8, 1.2), rng,
              _foliage_material(rng, spec), lv.get("shape"))
        stats["leaves"] += 1


def _inside(poly, y, z):
    inside = False
    for i in range(len(poly)):
        (y1, z1), (y2, z2) = poly[i], poly[(i + 1) % len(poly)]
        if (z1 > z) != (z2 > z) and y < y1 + (z - z1) * (y2 - y1) / (z2 - z1):
            inside = not inside
    return inside


def _hedge_lowpoly(g, spec, stats):
    """A low-poly hedge: a few slightly uneven prisms of its cross-section along its length."""
    rng = random.Random(spec["seed"] * 7919 + 1)
    D = spec["crown_width_ratio"] * spec["height"]
    L = spec["hedge"]["length"]
    k = max(1, math.ceil(L / max(1.0, 1.5 * D)))
    for i in range(k):
        x0, x1 = -L / 2 + i * L / k, -L / 2 + (i + 1) * L / k
        prof = _hedge_profile(spec, rng.uniform(0.95, 1.0), rng.uniform(0.96, 1.0))
        g.prism(prof, x0, x1, _foliage_material(rng, spec))
        stats["clumps"] += 1
    return g, stats


def build_plant(spec, uvs=False):
    """Grow and mesh a plant. Returns (geometry, stats). uvs=True also writes texture coordinates
    (g.uvs); the vertices and faces are the same either way."""
    spec = seasonal(spec)
    g = Geometry(uvs)
    low = spec.get("detail", "full") == "lowpoly"
    arche = spec["archetype"]
    if arche == "grass":
        return _grass(g, spec, low)
    stems = calibrated_skeleton(spec)
    lv = spec["leaves"]
    H = spec["height"]
    stats = {"stems": len(stems), "leaves": 0, "clumps": 0, "fronds": 0}
    clip = _hedge_clip(spec) if arche == "hedge" else None
    if clip is not None:
        for st in stems:
            st.points = [clip(p, st.radii[0]) for p in st.points]
        if low and not spec.get("_bare"):
            return _hedge_lowpoly(g, spec, stats)

    # branches: low-poly drops thin twigs and uses fewer sides
    for st in stems:
        if low and (st.level >= 2 or (arche == "bamboo" and st.level >= 1)):
            continue
        sides = (6 if st.level == 0 else 5 if st.level == 1 else 4) if not low else (5 if st.level == 0 else 3)
        if st.radii[0] < 0.006 and not low:
            sides = 3
        pts, radii = st.points, st.radii
        if low and arche == "bamboo":     # culms: three sides, four rings
            n = len(pts) - 1
            keep = sorted({0, n // 3, 2 * n // 3, n})
            pts, radii, sides = [pts[i] for i in keep], [radii[i] for i in keep], 3
        g.tube(pts, radii, sides, "bark", cap_base=(st.level == 0), cap_tip=True)

    foliage_rng = random.Random(spec["seed"] * 7919 + 1)
    if spec.get("_bare"):          # winter: a deciduous plant shows only its branches
        return g, stats
    fl, fr = spec.get("flowers"), spec.get("fruit")
    # flowers and fruit draw from their own random streams, so the leaves are the same with or without them
    flower_rng = random.Random(spec["seed"] * 7919 + 2)
    fruit_rng = random.Random(spec["seed"] * 7919 + 3)
    if fl or fr:
        stats.update(flowers=0, fruit=0)
    if spec["archetype"] == "palm":
        top = stems[0].points[-1]
        n = max(3, round(6 + 14 * lv["density"]))
        for k in range(n):
            az = 2 * math.pi * k / n + foliage_rng.uniform(-0.2, 0.2)
            _frond(g, top, az, lv["size"] * foliage_rng.uniform(0.85, 1.1), spec, foliage_rng,
                   _foliage_material(foliage_rng, spec), 3 if low else 8)
            stats["fronds"] += 1
        return g, stats

    terminals = [s for s in stems if not s.children and s.level > 0]
    if not terminals:  # no branches at all: leaves on the trunk tops
        terminals = [s for s in stems if s.level == 0]
    if low:
        # crown clumps on the main branches. Size from crown volume: N clumps of radius r fill about a
        # third of the crown envelope, so slender and wide crowns both look full.
        crown_r = spec["crown_width_ratio"] * H / 2
        crown_len = max(H * (1 - spec["trunk_ratio"]), 0.3)
        main = [s for s in stems if s.level == 1] or terminals
        ts = [0.6, 1.0] if len(main) < 20 else [0.85]
        if arche == "bamboo":       # leaves on the upper culms, not on every twig
            main, ts = [s for s in stems if s.level == 0], [0.7, 0.92]
        n_clumps = max(len(main) * len(ts), 1)
        size = max((0.5 * crown_r * crown_r * crown_len / n_clumps) ** (1 / 3), lv["size"] * 2)
        weeping = spec["gravitropism"] < -0.5
        for st in main:
            for t in ts:
                if foliage_rng.random() > 0.35 + 0.65 * lv["density"]:
                    continue
                p, _, _ = st.at(t)
                r = size * foliage_rng.uniform(0.8, 1.15)
                if weeping:  # curtains of foliage hanging below the branch
                    rz = r * 1.9
                    p = (p[0], p[1], max(p[2] - rz * 0.6, rz))   # bottom of the clump stays above ground
                    radii = (r * 0.8, r * 0.8, rz)
                else:
                    radii = (r, r, r * (0.6 if spec["archetype"] == "conifer" else 0.85))
                f0 = len(g.faces)
                g.blob(p, radii, _foliage_material(foliage_rng, spec))
                stats["clumps"] += 1
                if fl:     # blossom: a share of the clump's faces in the flower colour (no extra faces)
                    k = g.mat("flower")
                    for i in range(f0, len(g.faces)):
                        if flower_rng.random() < fl["density"] * 0.5:
                            g.face_materials[i] = k
                            stats["flowers"] += 1
                if fr and stats["fruit"] < LOWPOLY_FRUIT_MAX and fruit_rng.random() < fr["density"] * 0.8:
                    # fruit on the lower half of the clump, drawn larger than life so it reads at a distance
                    for _ in range(2):
                        a = fruit_rng.uniform(0, 2 * math.pi)
                        c = (p[0] + radii[0] * 0.9 * math.cos(a), p[1] + radii[1] * 0.9 * math.sin(a),
                             max(p[2] - radii[2] * 0.35, fr["size"]))
                        g.octa(c, max(fr["size"] * 1.5, 0.05), "fruit")
                        stats["fruit"] += 1
        if spec["archetype"] != "shrub":  # a cap on the leader so the crown has a top
            top = max((s for s in stems if s.level == 0), key=lambda s: s.points[-1][2]).points[-1]
            r = size * 0.85
            g.blob(top, (r, r, r * 0.9), _foliage_material(foliage_rng, spec))
            stats["clumps"] += 1
        return g, stats

    # full detail: foliage cards on the terminal branches. A broad-leaf card stands for a small
    # cluster of leaves (CLUSTER x leaf size), so crowns read as full at any viewing distance.
    CLUSTER = 4.0
    budget = 6000   # cluster points; broad leaves place 3 cards per point
    card = lv["size"] * (CLUSTER if lv["type"] == "broad" else 1.0)
    spacing = card * (0.35 if lv["type"] == "broad" else 0.22)
    per_stem = [int(st.length * 0.75 / max(spacing, 1e-3) * lv["density"]) + (1 if lv["density"] > 0 else 0)
                for st in terminals]
    scale = min(1.0, budget / (sum(per_stem) or 1))
    # the top of each trunk (the leader) carries foliage too, so the crown has no bare spike
    if spec["archetype"] in ("broadleaf", "shrub") and lv["density"] > 0 and any(s.level > 0 for s in terminals):
        for tr in (s for s in stems if s.level == 0):
            top = Stem(tr.points[-3:], tr.radii[-3:], 0, tr.length * 2 / max(len(tr.points) - 1, 1))
            terminals.append(top)
            per_stem.append(int(top.length * 0.75 / max(spacing, 1e-3) * lv["density"]) + (1 if lv["density"] > 0 else 0))
    for st, n in zip(terminals, per_stem):
        n = max(int(round(n * scale)), 1 if lv["density"] > 0 else 0)
        for k in range(n):
            t = 0.25 + 0.75 * (k + foliage_rng.random()) / max(n, 1)
            p, d, _ = st.at(t)
            p = (p[0], p[1], max(p[2], card * 0.7))   # cards near the ground stay above it
            if clip is not None:
                p = clip(p, card * 0.9)
            mat = _foliage_material(foliage_rng, spec)
            if lv["type"] == "needle":
                _needles(g, p, d, card * foliage_rng.uniform(0.8, 1.1), foliage_rng, mat)
                stats["leaves"] += 1
            else:
                for _ in range(3):  # a small cluster of cards around the twig
                    off = (foliage_rng.uniform(-1, 1), foliage_rng.uniform(-1, 1), foliage_rng.uniform(-1, 1))
                    _leaf(g, add(p, mul(off, card * 0.45)), d, card * foliage_rng.uniform(0.8, 1.2), foliage_rng, mat,
                          lv.get("shape"))
                    stats["leaves"] += 1
            n_fl = 0
            if fl:     # blossom clusters among the leaves (2 per cluster point at density 1), facing outwards
                n_fl = int(fl["density"] * 2.0) + (flower_rng.random() < fl["density"] * 2.0 % 1.0)
            for _ in range(n_fl):
                radius = max(fl["size"], 0.45 * card) * 1.2 * flower_rng.uniform(0.8, 1.2)
                out = norm(add(d, (flower_rng.uniform(-0.6, 0.6), flower_rng.uniform(-0.6, 0.6), 0.3)))
                c = add(p, mul(out, card * flower_rng.uniform(0.3, 0.7)))
                _flower(g, (c[0], c[1], min(max(c[2], radius), H - radius)), out, radius, flower_rng)
                stats["flowers"] += 1
            if fr and fruit_rng.random() < fr["density"] * 0.3:
                r = fr["size"] / 2 * fruit_rng.uniform(0.9, 1.3)
                c = add(p, (fruit_rng.uniform(-1, 1) * card * 0.3, fruit_rng.uniform(-1, 1) * card * 0.3, -r * 1.6))
                g.octa((c[0], c[1], max(c[2], r)), r, "fruit")
                stats["fruit"] += 1
    if clip is not None and lv["density"] > 0:
        _hedge_shell(g, spec, max(card, 0.1), stats)
    return g, stats
