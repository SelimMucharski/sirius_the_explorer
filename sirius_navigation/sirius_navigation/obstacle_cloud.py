from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class ObstacleFilter:
    min_height: float = 0.15
    max_height: float = 1.3
    min_range: float = 0.3
    max_range: float = 8.0
    stride: int = 4
    ground_cell_size: float = 0.15
    low_height: float = 0.0

    def __post_init__(self):
        if not 0.0 < self.min_height < self.max_height or self.min_range >= self.max_range:
            raise ValueError('invalid filter bounds')
        if not 0.0 <= self.low_height < self.min_height:
            raise ValueError('low_height must be in [0, min_height)')
        if self.stride < 1:
            raise ValueError('stride must be >= 1')
        if self.ground_cell_size <= 0.0:
            raise ValueError('ground_cell_size must be > 0')


@dataclass(frozen=True)
class TerrainPrior:
    heights: np.ndarray
    origin_x: float
    origin_y: float
    resolution: float
    margin: float = 0.05
    fit_tolerance: float = 0.05
    min_fit_points: int = 30

    def __post_init__(self):
        if self.heights.ndim != 2 or self.resolution <= 0.0 or self.margin < 0.0:
            raise ValueError('invalid terrain prior')

    def height_at(self, xy: np.ndarray) -> np.ndarray:
        j = np.floor((xy[:, 0] - self.origin_x) / self.resolution).astype(np.int64)
        i = np.floor((xy[:, 1] - self.origin_y) / self.resolution).astype(np.int64)
        rows, cols = self.heights.shape
        inside = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
        h = np.full(xy.shape[0], np.nan)
        h[inside] = self.heights[i[inside], j[inside]]
        return h


def fit_ground_offset(xy: np.ndarray, residual: np.ndarray, tolerance: float,
                      min_points: int = 30, iterations: int = 4):
    keep = np.isfinite(residual)
    coef = None
    for _ in range(iterations):
        if keep.sum() < min_points:
            return coef
        x, y, r = xy[keep, 0], xy[keep, 1], residual[keep]
        if np.ptp(x) > 0.5 and np.ptp(y) > 0.5:
            a = np.column_stack([np.ones_like(x), x, y])
            coef = np.linalg.lstsq(a, r, rcond=None)[0]
        else:
            coef = np.array([np.median(r), 0.0, 0.0])
        dev = residual - (coef[0] + coef[1] * xy[:, 0] + coef[2] * xy[:, 1])
        keep = np.isfinite(residual) & (dev < tolerance) & (dev > -0.3)
    return coef


@dataclass(frozen=True)
class OrientedBox:
    rotation: np.ndarray
    center: np.ndarray
    half_extents: np.ndarray


def remove_points_in_boxes(points: np.ndarray, boxes, padding: float = 0.0) -> np.ndarray:
    keep = np.ones(points.shape[0], dtype=bool)
    for b in boxes:
        local = (points - b.center) @ b.rotation
        keep &= ~np.all(np.abs(local) <= b.half_extents + padding, axis=1)
    return points[keep]


def depth_to_points(depth_m: np.ndarray, k: PinholeIntrinsics, stride: int) -> np.ndarray:
    d = depth_m[::stride, ::stride]
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    z = d.reshape(-1)
    valid = np.isfinite(z) & (z > 0.0)
    z = z[valid]
    x = (u.reshape(-1)[valid] - k.cx) * z / k.fx
    y = (v.reshape(-1)[valid] - k.cy) * z / k.fy
    return np.stack([x, y, z], axis=1)


def _local_ground(base: np.ndarray, cell: float) -> np.ndarray:
    ij = np.floor(base[:, :2] / cell).astype(np.int64)
    ij -= ij.min(axis=0) - 1
    shape = tuple(ij.max(axis=0) + 2)
    cell_min = np.full(shape, np.inf)
    np.minimum.at(cell_min, (ij[:, 0], ij[:, 1]), base[:, 2])
    neigh_min = cell_min.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                shifted = np.roll(np.roll(cell_min, di, axis=0), dj, axis=1)
                np.minimum(neigh_min, shifted, out=neigh_min)
    return neigh_min[ij[:, 0], ij[:, 1]]


def height_above_prior(base: np.ndarray, local_height: np.ndarray, min_height: float,
                       prior: TerrainPrior, base_to_map) -> np.ndarray:
    rot, trans = base_to_map
    in_map = base @ np.asarray(rot).T + np.asarray(trans)
    residual = in_map[:, 2] - prior.height_at(in_map[:, :2])
    candidates = np.where(local_height < min_height, residual, np.nan)
    coef = fit_ground_offset(base[:, :2], candidates, prior.fit_tolerance, prior.min_fit_points)
    if coef is None:
        return np.full(base.shape[0], np.nan)
    return residual - (coef[0] + coef[1] * base[:, 0] + coef[2] * base[:, 1])


def classify_points(points_optical: np.ndarray, rotation: np.ndarray, translation: np.ndarray,
                    f: ObstacleFilter, self_boxes=(), self_padding: float = 0.0,
                    prior: TerrainPrior = None, base_to_map=None):
    obstacles, _, ground = classify_points_low(points_optical, rotation, translation, f,
                                               self_boxes, self_padding, prior, base_to_map)
    return obstacles, ground


def classify_points_low(points_optical: np.ndarray, rotation: np.ndarray,
                        translation: np.ndarray, f: ObstacleFilter, self_boxes=(),
                        self_padding: float = 0.0, prior: TerrainPrior = None, base_to_map=None):
    empty = np.zeros((0, 3), dtype=np.float32)
    rng = np.linalg.norm(points_optical, axis=1)
    pts = points_optical[(rng >= f.min_range) & (rng <= f.max_range)]
    base = remove_points_in_boxes(pts @ rotation.T + translation, self_boxes, self_padding)
    if base.shape[0] == 0:
        return empty, empty, empty
    local = base[:, 2] - _local_ground(base, f.ground_cell_size)
    height = local
    above_prior = np.full(base.shape[0], np.nan)
    if prior is not None and base_to_map is not None:
        above_prior = height_above_prior(base, local, f.min_height, prior, base_to_map)
        above = above_prior - prior.margin
        height = np.where(np.isfinite(above), np.maximum(local, above), local)
    obstacle = (height >= f.min_height) & (height <= f.max_height)
    ground = height < f.min_height
    low = np.zeros(base.shape[0], dtype=bool)
    if f.low_height > 0.0:
        low = (ground & (local >= f.low_height)
               & ~(np.isfinite(above_prior) & (above_prior < f.low_height)))
    return (base[obstacle].astype(np.float32), base[low].astype(np.float32),
            base[ground].astype(np.float32))


def filter_obstacles(points_optical: np.ndarray, rotation: np.ndarray, translation: np.ndarray,
                     f: ObstacleFilter) -> np.ndarray:
    return classify_points(points_optical, rotation, translation, f)[0]
