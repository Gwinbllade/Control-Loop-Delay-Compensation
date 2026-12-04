"""Software scene renderer on numpy + cv2 (no OpenGL).

The camera is a pinhole: position, yaw, pitch (axis convention -- tracker/sim/settings.py),
horizontal field of view and resolution. Pipeline of one frame:

    sky (vertical gradient by the elevation angle of each row)
    -> ground (one large plane) and grid lines on it
    -> faces of all meshes: world -> camera -> near-plane clipping ->
       projection -> depth sorting (painter's algorithm) ->
       cv2.fillPoly with LINE_AA and subpixel precision
    -> lines on top (wireframes, directions).

Flat shading: face color × (ambient + diffuse · max(0, n·L)).
The same code renders the tracker camera frame and the overview scene in the GUI.

Screen coordinates are continuous: pixel (i, j) occupies [i, i+1) × [j, j+1),
the frame center is (W/2, H/2), as in PanTiltController.
"""

import math

import cv2
import numpy as np

NEAR = 0.1  # near clipping plane, m
_SHIFT = 2  # subpixel bits for cv2.fillPoly / polylines
_SCALE = 1 << _SHIFT

LIGHT_DIR = np.array([-0.35, -0.45, 0.82])
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)
AMBIENT = 0.55
DIFFUSE = 0.45

# BGR colors.
SKY_HORIZON = np.array([246.0, 236.0, 218.0])
SKY_ZENITH = np.array([232.0, 186.0, 128.0])
GROUND_HAZE = np.array([150.0, 186.0, 172.0])


def basis(yaw_deg, pitch_deg):
    """Camera unit vectors in world axes: r -- right, u -- up, d -- forward."""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    cp, sp, cyw, syw = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    d = np.array([-syw * cp, cyw * cp, sp])
    r = np.array([cyw, syw, 0.0])
    u = np.cross(r, d)
    return r, u, d


class PinholeCamera:
    """Pinhole camera. The same for the tracker frame and for the overview camera."""

    def __init__(self, width, height, hfov_deg, position=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0):
        self.width, self.height = int(width), int(height)
        self.hfov_deg = float(hfov_deg)
        self.f = (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)
        self.cx, self.cy = self.width / 2, self.height / 2
        self.position = np.asarray(position, float)
        self.yaw, self.pitch = float(yaw), float(pitch)

    def set_pose(self, position, yaw, pitch):
        self.position = np.asarray(position, float)
        self.yaw, self.pitch = float(yaw), float(pitch)

    @property
    def vfov_deg(self):
        return math.degrees(2 * math.atan(self.cy / self.f))

    def rotation(self):
        """3×3 matrix: rows -- r, u, d (world -> camera)."""
        return np.stack(basis(self.yaw, self.pitch))

    def to_camera(self, points):
        """World points (N, 3) -> camera coordinates (right, up, depth)."""
        return (np.asarray(points, float) - self.position) @ self.rotation().T

    def project_camera(self, pc):
        """Camera coordinates (N, 3) with depth > 0 -> pixels (N, 2)."""
        z = pc[:, 2]
        return np.stack([self.cx + self.f * pc[:, 0] / z, self.cy - self.f * pc[:, 1] / z], axis=1)

    def project(self, point):
        """One world point -> (x, y) in pixels or None if it is behind the camera."""
        pc = self.to_camera(np.asarray(point, float)[None])[0]
        if pc[2] <= NEAR:
            return None
        x, y = self.project_camera(pc[None])[0]
        return float(x), float(y)

    def pixel_ray(self, x, y):
        """Pixels (x, y) -> unit ray direction in world axes."""
        r, u, d = basis(self.yaw, self.pitch)
        v = d + r * (x - self.cx) / self.f - u * (y - self.cy) / self.f
        return v / np.linalg.norm(v)


def _unit(v):
    """Row normalization (normals after a rotation with scaling)."""
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


class Mesh:
    """A set of flat faces with a color for each (BGR, 0..255).

    two_sided=False -- a convex closed body: normals are oriented outwards
    (from the mesh centroid), back faces are culled. two_sided=True --
    thin flat parts (propellers): the face is visible from both sides.
    shade=False -- color without shading (emissive parts, e.g. indicators).
    """

    def __init__(self, verts, faces, colors, two_sided=False, shade=True, _normals=None):
        self.verts = np.asarray(verts, float).reshape(-1, 3)
        faces = [np.asarray(f, int) for f in faces]
        colors = np.asarray(colors, float).reshape(-1, 3)
        if len(colors) == 1 and len(faces) > 1:
            colors = np.repeat(colors, len(faces), axis=0)
        self.colors = colors
        self.two_sided = two_sided
        self.shade = shade
        if _normals is None:
            center = self.verts.mean(axis=0)
            normals = []
            for i, f in enumerate(faces):
                p = self.verts[f]
                n = np.cross(p[1] - p[0], p[2] - p[0])
                norm = np.linalg.norm(n)
                n = n / norm if norm > 0 else np.array([0.0, 0.0, 1.0])
                if not two_sided and np.dot(n, p.mean(axis=0) - center) < 0:
                    n = -n
                    faces[i] = f[::-1].copy()
                normals.append(n)
            _normals = np.array(normals).reshape(-1, 3)
        self.faces = faces
        self.normals = _normals

    def transformed(self, rot=None, offset=(0.0, 0.0, 0.0)):
        """A copy transformed by the matrix rot (3×3: rotation, possibly with scaling) and shifted by offset."""
        rot = np.eye(3) if rot is None else np.asarray(rot, float)
        return Mesh(self.verts @ rot.T + np.asarray(offset, float), self.faces, self.colors,
                    self.two_sided, self.shade, _normals=_unit(self.normals @ rot.T))

    @staticmethod
    def merge(meshes):
        """Merges meshes into one (for speed: one set of arrays per frame)."""
        return _Packed(meshes)


class _Packed:
    """Meshes merged into shared arrays; everything that does not depend on the camera -- in advance."""

    def __init__(self, meshes):
        meshes = [m for m in meshes if m is not None and len(m.faces)]
        verts, faces, colors, normals, two, shade = [], [], [], [], [], []
        offset = 0
        for m in meshes:
            verts.append(m.verts)
            faces.extend(f + offset for f in m.faces)
            colors.append(m.colors)
            normals.append(m.normals)
            two.extend([m.two_sided] * len(m.faces))
            shade.extend([m.shade] * len(m.faces))
            offset += len(m.verts)
        self.verts = np.concatenate(verts) if verts else np.zeros((0, 3))
        self.faces = faces
        self.colors = np.concatenate(colors) if colors else np.zeros((0, 3))
        self.normals = np.concatenate(normals) if normals else np.zeros((0, 3))
        self.two_sided = np.array(two, bool)
        self.shade = np.array(shade, bool)
        k = max((len(f) for f in faces), default=3)
        # Face indices padded with the first vertex to equal length
        # (for vectorized computation of depth and bounds).
        self.pad = np.array([np.concatenate([f, np.full(k - len(f), f[0])]) for f in faces],
                            int).reshape(-1, k)
        self.first = self.pad[:, 0] if len(faces) else np.zeros(0, int)

    def transformed(self, rot=None, offset=(0.0, 0.0, 0.0)):
        """A copy rotated by rot (3×3) and shifted by offset; the topology is not recomputed."""
        rot = np.eye(3) if rot is None else np.asarray(rot, float)
        out = _Packed.__new__(_Packed)
        out.__dict__.update(self.__dict__)
        out.verts = self.verts @ rot.T + np.asarray(offset, float)
        out.normals = _unit(self.normals @ rot.T)
        return out


class Ground:
    """The plane z = 0 with a grid of lines."""

    def __init__(self, color, grid_color, extent=300.0, grid_extent=60.0, grid_step=2.0):
        self.color = tuple(float(c) for c in color)
        self.grid_color = tuple(float(c) for c in grid_color)
        e = extent
        self.quad = np.array([[-e, -e, 0], [e, -e, 0], [e, e, 0], [-e, e, 0]], float)
        ticks = np.arange(-grid_extent, grid_extent + 1e-9, grid_step)
        g = grid_extent
        segs = [[[t, -g, 0], [t, g, 0]] for t in ticks] + [[[-g, t, 0], [g, t, 0]] for t in ticks]
        self.grid = np.array(segs, float)


def _clip_near(poly):
    """Clipping of a convex/simple polygon (camera coordinates) by the plane z = NEAR."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina, inb = a[2] >= NEAR, b[2] >= NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out) if len(out) >= 3 else None


def _clip_2d(pts, lo_x, lo_y, hi_x, hi_y):
    """Clipping of a polygon in pixels by a rectangle (Sutherland–Hodgman)."""
    for axis, bound, keep_greater in ((0, lo_x, True), (0, hi_x, False),
                                      (1, lo_y, True), (1, hi_y, False)):
        out = []
        n = len(pts)
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            ina = a[axis] >= bound if keep_greater else a[axis] <= bound
            inb = b[axis] >= bound if keep_greater else b[axis] <= bound
            if ina:
                out.append(a)
            if ina != inb:
                t = (bound - a[axis]) / (b[axis] - a[axis])
                out.append(a + t * (b - a))
        if len(out) < 3:
            return None
        pts = np.array(out)
    return pts


def _to_cv(pts):
    """Continuous pixels -> OpenCV integer coordinates with _SHIFT subpixel bits."""
    return np.round((pts - 0.5) * _SCALE).astype(np.int32)


class Renderer:
    """Draws the scene from any PinholeCamera."""

    def __init__(self, ground=None):
        self.ground = ground

    # ---- background ----
    def _sky(self, cam):
        rows = np.arange(cam.height) + 0.5
        elev = cam.pitch + np.degrees(np.arctan((cam.cy - rows) / cam.f))
        k = np.clip(elev / 55.0, 0.0, 1.0)[:, None]
        col = SKY_HORIZON * (1 - k) + SKY_ZENITH * k
        below = elev < 0
        col[below] = GROUND_HAZE
        line = col.astype(np.uint8)
        return np.ascontiguousarray(np.broadcast_to(line[:, None, :], (cam.height, cam.width, 3)))

    def _guard(self, cam):
        gx, gy = 2.0 * cam.width, 2.0 * cam.height
        return -gx, -gy, cam.width + gx, cam.height + gy

    def _fill(self, img, cam, pts2, color, guard):
        if (pts2[:, 0].min() < guard[0] or pts2[:, 1].min() < guard[1]
                or pts2[:, 0].max() > guard[2] or pts2[:, 1].max() > guard[3]):
            pts2 = _clip_2d(pts2, *guard)
            if pts2 is None:
                return
        cv2.fillPoly(img, [_to_cv(pts2)], color, cv2.LINE_AA, _SHIFT)

    def _fill_world_poly(self, img, cam, world_pts, color, guard):
        pc = cam.to_camera(world_pts)
        if pc[:, 2].max() < NEAR:
            return
        if pc[:, 2].min() < NEAR:
            pc = _clip_near(pc)
            if pc is None:
                return
        self._fill(img, cam, cam.project_camera(pc), color, guard)

    # ---- lines ----
    def draw_segments(self, img, cam, segs, color, thickness=1):
        """Segments (M, 2, 3) in world coordinates, with near-plane clipping."""
        segs = np.asarray(segs, float).reshape(-1, 2, 3)
        if not len(segs):
            return
        pc = cam.to_camera(segs.reshape(-1, 3)).reshape(-1, 2, 3)
        za, zb = pc[:, 0, 2], pc[:, 1, 2]
        keep = np.maximum(za, zb) >= NEAR
        pc, za, zb = pc[keep], za[keep], zb[keep]
        if not len(pc):
            return
        a, b = pc[:, 0].copy(), pc[:, 1].copy()
        t = np.clip((NEAR - za) / np.where(zb != za, zb - za, 1.0), 0.0, 1.0)[:, None]
        a = np.where((za < NEAR)[:, None], a + t * (b - a), a)
        t = np.clip((NEAR - zb) / np.where(za != zb, za - zb, 1.0), 0.0, 1.0)[:, None]
        b = np.where((zb < NEAR)[:, None], b + t * (a - b), b)
        pa, pb = cam.project_camera(a), cam.project_camera(b)
        lines = _to_cv(np.stack([pa, pb], axis=1))
        lim = 1 << 26  # protection against overflow in OpenCV's internal arithmetic
        ok = np.abs(lines).max(axis=(1, 2)) < lim
        cv2.polylines(img, list(lines[ok].reshape(-1, 2, 1, 2)), False, color, thickness,
                      cv2.LINE_AA, _SHIFT)

    def draw_polyline(self, img, cam, points, color, thickness=1):
        pts = np.asarray(points, float)
        if len(pts) < 2:
            return
        self.draw_segments(img, cam, np.stack([pts[:-1], pts[1:]], axis=1), color, thickness)

    # ---- frame ----
    def render(self, cam, meshes, lines=(), img=None):
        """Returns a BGR uint8 frame (H, W, 3).

        meshes -- a list of Mesh or already merged _Packed (Mesh.merge);
        lines -- a list of (segments (M, 2, 3), BGR color, thickness), drawn on top.
        """
        img = self._sky(cam) if img is None else img
        guard = self._guard(cam)
        if self.ground is not None:
            self._fill_world_poly(img, cam, self.ground.quad, self.ground.color, guard)
            self.draw_segments(img, cam, self.ground.grid, self.ground.grid_color, 1)

        packs = [m if isinstance(m, _Packed) else _Packed([m]) for m in meshes]
        packs = [p for p in packs if len(p.faces)]
        if packs:
            self._draw_faces(img, cam, packs, guard)
        for segs, color, thickness in lines:
            self.draw_segments(img, cam, segs, color, thickness)
        return img

    def _draw_faces(self, img, cam, packs, guard):
        rot = cam.rotation()
        all_pc, all_pad, faces, colors = [], [], [], []
        offset = 0
        for p in packs:
            pc = (p.verts - cam.position) @ rot.T
            # Normals: back faces are culled, two-sided ones are turned towards the camera.
            to_cam = cam.position - p.verts[p.first]
            facing = np.einsum("ij,ij->i", p.normals, to_cam)
            normals = np.where((p.two_sided & (facing < 0))[:, None], -p.normals, p.normals)
            visible = (facing > 0) | p.two_sided
            lam = np.clip(normals @ LIGHT_DIR, 0.0, 1.0)
            k = np.where(p.shade, AMBIENT + DIFFUSE * lam, 1.0)
            col = np.clip(p.colors * k[:, None], 0, 255)
            idx = np.nonzero(visible)[0]
            all_pc.append(pc)
            all_pad.append(p.pad[idx] + offset)
            faces.extend(p.faces[i] + offset for i in idx)
            colors.append(col[idx])
            offset += len(pc)
        pc = np.concatenate(all_pc)
        k = max(a.shape[1] for a in all_pad)
        pad = np.concatenate([np.concatenate([a, np.repeat(a[:, :1], k - a.shape[1], axis=1)], axis=1)
                              for a in all_pad])
        if not len(pad):
            return
        colors = np.concatenate(colors)
        z = pc[:, 2]
        zf = z[pad]
        zmax = zf.max(axis=1)
        zmin = zf.min(axis=1)
        depth = zf.mean(axis=1)

        safe_z = np.where(z > NEAR, z, 1.0)
        proj = np.stack([cam.cx + cam.f * pc[:, 0] / safe_z, cam.cy - cam.f * pc[:, 1] / safe_z], axis=1)
        px = proj[pad]
        front = zmin >= NEAR
        # Fully outside the frame (only for faces entirely in front of the camera).
        outside = front & ((px[:, :, 0].max(axis=1) < 0) | (px[:, :, 0].min(axis=1) > cam.width)
                           | (px[:, :, 1].max(axis=1) < 0) | (px[:, :, 1].min(axis=1) > cam.height))
        draw = (zmax >= NEAR) & ~outside
        order = np.nonzero(draw)[0]
        order = order[np.argsort(-depth[order], kind="stable")]
        for i in order:
            f = faces[i]
            if front[i]:
                pts2 = proj[f]
            else:
                poly = _clip_near(pc[f])
                if poly is None:
                    continue
                pts2 = cam.project_camera(poly)
            c = colors[i]
            self._fill(img, cam, pts2, (float(c[0]), float(c[1]), float(c[2])), guard)
