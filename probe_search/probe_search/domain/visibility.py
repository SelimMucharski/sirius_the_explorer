from dataclasses import dataclass
import math

from typing import Optional

import numpy as np
from probe_search.domain.params import CameraParams, OcclusionParams
from probe_search.domain.terrain import Grid, HeightMap
from scipy.ndimage import maximum_filter, median_filter


@dataclass(frozen=True)
class CameraPose:
    position: np.ndarray
    R: np.ndarray

    @property
    def forward(self) -> np.ndarray:
        return self.R[:, 0]


DEPTH_SAMPLES = np.array([[0.0, 0.0], [-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25],
                          [0.25, 0.25]])
N_SUB = 2 * len(DEPTH_SAMPLES)


def sub_weights(lying_fraction: float) -> np.ndarray:
    return np.repeat(np.array([1.0 - lying_fraction, lying_fraction]) / len(DEPTH_SAMPLES),
                     len(DEPTH_SAMPLES))


@dataclass(frozen=True)
class VisibleSet:
    ids: np.ndarray
    r: np.ndarray
    alpha: np.ndarray
    frac: Optional[np.ndarray] = None
    sub: Optional[np.ndarray] = None
    sub_w: Optional[np.ndarray] = None

    @staticmethod
    def empty() -> 'VisibleSet':
        return VisibleSet(np.empty(0, np.int64), np.empty(0), np.empty(0))

    def __len__(self):
        return len(self.ids)

    def union(self, other: 'VisibleSet') -> 'VisibleSet':
        mine = ~(np.isin(self.ids, other.ids) & (self._frac() <= 0))
        extra = ~np.isin(other.ids, self.ids[mine])
        frac = sub = None
        if self.frac is not None or other.frac is not None:
            frac = np.concatenate([self._frac()[mine], other._frac()[extra]])
        sub_w = self.sub_w if self.sub_w is not None else other.sub_w
        if self.sub is not None or other.sub is not None:
            sub = np.concatenate([self._sub()[mine], other._sub()[extra]])
        return VisibleSet(np.concatenate([self.ids[mine], other.ids[extra]]),
                          np.concatenate([self.r[mine], other.r[extra]]),
                          np.concatenate([self.alpha[mine], other.alpha[extra]]), frac,
                          sub, sub_w)

    def _frac(self) -> np.ndarray:
        return np.ones(len(self.ids)) if self.frac is None else self.frac

    def _sub(self) -> np.ndarray:
        if self.sub is not None:
            return self.sub
        return np.repeat(self._frac()[:, None], N_SUB, axis=1)


@dataclass(frozen=True)
class DepthImage:
    depth: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    position: np.ndarray
    R: np.ndarray

    def visible(self, points: np.ndarray, margin: float) -> np.ndarray:
        pc = (points - self.position) @ self.R
        z = pc[:, 2]
        front = z > 1e-6
        zs = np.where(front, z, 1.0)
        u = np.round(self.fx * pc[:, 0] / zs + self.cx).astype(int)
        v = np.round(self.fy * pc[:, 1] / zs + self.cy).astype(int)
        H, W = self.depth.shape
        inside = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d = np.full(len(points), np.inf)
        d[inside] = self._smoothed()[v[inside], u[inside]]
        d = np.where(np.isfinite(d) & (d > 0), d, np.inf)
        return d >= z - margin

    def _smoothed(self) -> np.ndarray:
        img = np.where(np.isfinite(self.depth) & (self.depth > 0), self.depth, np.inf)
        return median_filter(img, size=3, mode='nearest')


class Occluders:
    def __init__(self, grid: Grid):
        self.grid = grid
        self.top = np.full(grid.size, -np.inf)
        self._wide = self.top

    @property
    def empty(self) -> bool:
        return not np.isfinite(self.top).any()

    def add(self, points: np.ndarray, min_rise: float) -> np.ndarray:
        if len(points) == 0:
            return np.empty(0, np.int64)
        k = self.grid.flat_index(points[:, 0], points[:, 1])
        ok = k >= 0
        k, z = k[ok], points[ok, 2]
        top = np.full(self.grid.size, -np.inf)
        np.maximum.at(top, k, z)
        cells = np.flatnonzero(top > np.where(np.isfinite(self.top), self.top + min_rise,
                                              -np.inf))
        self.top[cells] = top[cells]
        if len(cells):
            self._wide = maximum_filter(self.top.reshape(self.grid.shape), size=3,
                                        mode='constant', cval=-np.inf).ravel()
        return cells

    def top_at(self, x, y) -> np.ndarray:
        k = self.grid.flat_index(x, y)
        return np.where(k >= 0, self._wide[np.maximum(k, 0)], -np.inf)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def base_rotation(psi: float, grad_x: float, grad_y: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    fwd = np.array([c, s, grad_x * c + grad_y * s])
    left = np.array([-s, c, -grad_x * s + grad_y * c])
    fwd /= np.linalg.norm(fwd)
    left -= fwd * (left @ fwd)
    left /= np.linalg.norm(left)
    return np.column_stack([fwd, left, np.cross(fwd, left)])


class Visibility:
    def __init__(self, heightmap: HeightMap, grid: Grid, cam: CameraParams,
                 hfov: float, vfov: float, base_radius: float = 0.5,
                 occlusion: Optional[OcclusionParams] = None):
        self.hm = heightmap
        self.grid = grid
        self.cam = cam
        self.hfov, self.vfov = hfov, vfov
        self.cx, self.cy = grid.centers()
        h_cell = heightmap.height_at(self.cx, self.cy)
        self.cell_valid = heightmap.is_valid_at(self.cx, self.cy)
        self.cz = h_cell + cam.target_height
        self.occlusion = occlusion
        self.occluders: Optional[Occluders] = None
        self.depth_stats = [0, 0.0]
        if occlusion is not None:
            self.sample_heights = np.array([occlusion.target_height, occlusion.lying_height])
            self.sample_weights = np.array([1.0 - occlusion.lying_fraction,
                                            occlusion.lying_fraction])
            self.sub_w = sub_weights(occlusion.lying_fraction)
            if occlusion.obstacles:
                self.occluders = Occluders(heightmap.grid)
        self._gx, self._gy = heightmap.gradient(base_radius)

    def gradient_at(self, x: float, y: float):
        i, j = self.hm.grid.cell_of(x, y)
        i = int(np.clip(i, 0, self.hm.grid.height - 1))
        j = int(np.clip(j, 0, self.hm.grid.width - 1))
        return float(self._gx[i, j]), float(self._gy[i, j])

    def camera_pose(self, x: float, y: float, psi: float) -> CameraPose:
        gx, gy = self.gradient_at(x, y)
        R_base = base_rotation(psi, gx, gy)
        base = np.array([x, y, float(self.hm.height_at(x, y))])
        pos = base + R_base @ np.array([self.cam.mount_x, 0.0, self.cam.mount_z])
        R_cam = R_base @ _rot_y(math.radians(self.cam.mount_pitch_deg))
        return CameraPose(pos, R_cam)

    def _cells_in_radius(self, x: float, y: float, radius: float) -> np.ndarray:
        g = self.grid
        i0, j0 = g.cell_of(x - radius, y - radius)
        i1, j1 = g.cell_of(x + radius, y + radius)
        i0, j0 = max(int(i0), 0), max(int(j0), 0)
        i1, j1 = min(int(i1), g.height - 1), min(int(j1), g.width - 1)
        if i0 > i1 or j0 > j1:
            return np.empty(0, np.int64)
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing='ij')
        ids = (ii * g.width + jj).ravel()
        d2 = (self.cx[ids] - x) ** 2 + (self.cy[ids] - y) ** 2
        return ids[(d2 <= radius * radius) & self.cell_valid[ids]]

    def _geometry(self, pose: CameraPose, ids: np.ndarray):
        v = np.stack([self.cx[ids], self.cy[ids], self.cz[ids]], axis=1) - pose.position
        vc = v @ pose.R
        r = np.linalg.norm(vc, axis=1)
        alpha = np.arccos(np.clip(vc[:, 0] / np.maximum(r, 1e-9), -1.0, 1.0))
        return r, alpha, vc

    def _in_frame(self, vc: np.ndarray) -> np.ndarray:
        x = np.maximum(vc[:, 0], 1e-9)
        m = math.radians(self.cam.frame_margin_deg)
        th = math.tan(max(self.hfov / 2 - m, 0.0))
        tv = math.tan(max(self.vfov / 2 - m, 0.0))
        return (vc[:, 0] > 0) & (np.abs(vc[:, 1]) <= x * th) & (np.abs(vc[:, 2]) <= x * tv)

    def _ray_samples(self, pose: CameraPose, ids: np.ndarray, r: np.ndarray):
        cam = self.cam
        n_s = max(1, int(math.ceil(float(r.max()) / cam.occlusion_step)))
        d = np.arange(1, n_s + 1) * cam.occlusion_step
        frac = d[None, :] / r[:, None]
        use = d[None, :] < (r[:, None] - cam.occlusion_skip_end)
        p0 = pose.position
        tx = p0[0] + frac * (self.cx[ids] - p0[0])[:, None]
        ty = p0[1] + frac * (self.cy[ids] - p0[1])[:, None]
        return frac, use, tx, ty

    def _obstacle_heights(self, pose: CameraPose, ids, frac, use, tx, ty) -> np.ndarray:
        p0 = pose.position
        top = self.occluders.top_at(tx, ty)
        h0 = self.hm.height_at(self.cx[ids], self.cy[ids])
        out = np.zeros((len(ids), 2), bool)
        for k, h in enumerate(self.sample_heights):
            tz = p0[2] + frac * (h0 + h - p0[2])[:, None]
            out[:, k] = ~np.any((tz < top) & use, axis=1)
        return out

    def _obstacle_fraction(self, pose: CameraPose, ids, frac, use, tx, ty) -> np.ndarray:
        return self._obstacle_heights(pose, ids, frac, use, tx, ty) @ self.sample_weights

    def _unoccluded(self, pose: CameraPose, ids: np.ndarray, r: np.ndarray):
        if len(ids) == 0:
            return np.zeros(0, bool), None
        frac, use, tx, ty = self._ray_samples(pose, ids, r)
        p0 = pose.position
        tz = p0[2] + frac * (self.cz[ids] - p0[2])[:, None]
        under = tz < self.hm.height_at(tx, ty) + self.cam.occlusion_margin
        ok = ~np.any(under & use, axis=1)
        occ = self.occluders
        f = None
        if occ is not None and not occ.empty and ok.any():
            f = np.zeros((len(ids), 2))
            f[ok] = self._obstacle_heights(pose, ids[ok], frac[ok], use[ok], tx[ok], ty[ok])
        return ok, f

    def clear_of_obstacles(self, pose: CameraPose, ids: np.ndarray, r: np.ndarray) -> np.ndarray:
        if len(ids) == 0 or self.occluders is None or self.occluders.empty:
            return np.ones(len(ids))
        frac, use, tx, ty = self._ray_samples(pose, ids, r)
        return self._obstacle_fraction(pose, ids, frac, use, tx, ty)

    def depth_sub(self, ids: np.ndarray, depth: DepthImage) -> np.ndarray:
        res, e = self.grid.res, self.occlusion.sample_extent
        n, k = len(ids), len(DEPTH_SAMPLES)
        offs = np.array([[0.0, 0.0], [e, 0.0], [-e, 0.0], [0.0, e], [0.0, -e]] if e > 0
                        else [[0.0, 0.0]])
        x = (self.cx[ids, None, None] + DEPTH_SAMPLES[None, :, None, 0] * res
             + offs[None, None, :, 0])
        y = (self.cy[ids, None, None] + DEPTH_SAMPLES[None, :, None, 1] * res
             + offs[None, None, :, 1])
        h0 = self.hm.height_at(x, y)
        out = np.zeros((n, N_SUB))
        for j, h in enumerate(self.sample_heights):
            pts = np.stack([x.ravel(), y.ravel(), (h0 + h).ravel()], axis=1)
            seen = depth.visible(pts, self.occlusion.depth_margin).reshape(n, k, len(offs))
            out[:, j * k:(j + 1) * k] = seen.all(axis=2)
        return out

    def depth_fraction(self, ids: np.ndarray, depth: DepthImage) -> np.ndarray:
        return self.depth_sub(ids, depth) @ self.sub_w

    def visible(self, pose: CameraPose, depth: Optional[DepthImage] = None) -> VisibleSet:
        cam = self.cam
        ids = self._cells_in_radius(pose.position[0], pose.position[1], cam.r_max)
        if len(ids) == 0:
            return VisibleSet.empty()
        r, alpha, vc = self._geometry(pose, ids)
        ok = self._in_frame(vc) & (r >= cam.r_min) & (r <= cam.r_max)
        ids, r, alpha = ids[ok], r[ok], alpha[ok]
        ok, f = self._unoccluded(pose, ids, r)
        if depth is not None and self.occlusion is not None and self.occlusion.depth and ok.any():
            ids, r, alpha = ids[ok], r[ok], alpha[ok]
            sub = self.depth_sub(ids, depth)
            f = sub @ self.sub_w
            self.depth_stats[0] += len(f)
            self.depth_stats[1] += float((1.0 - f).sum())
            return VisibleSet(ids, r, alpha, f, sub, self.sub_w)
        if f is not None:
            sub = np.repeat(f, len(DEPTH_SAMPLES), axis=1)
            frac = sub @ self.sub_w
            ok &= frac > 0
            return VisibleSet(ids[ok], r[ok], alpha[ok], frac[ok], sub[ok], self.sub_w)
        return VisibleSet(ids[ok], r[ok], alpha[ok])

    def visible_from(self, x: float, y: float, psi: float) -> VisibleSet:
        return self.visible(self.camera_pose(x, y, psi))

    def cells_near(self, pose: CameraPose, points_xy: np.ndarray, radius: float) -> VisibleSet:
        if len(points_xy) == 0:
            return VisibleSet.empty()
        ids = np.unique(np.concatenate(
            [self._cells_in_radius(px, py, radius) for px, py in points_xy]))
        if len(ids) == 0:
            return VisibleSet.empty()
        r, alpha, _ = self._geometry(pose, ids)
        return VisibleSet(ids, r, alpha)
