import math

from conftest import default_params, flat, make_heightmap, ridge
import numpy as np
from probe_search.domain.params import with_section
from probe_search.domain.visibility import base_rotation, Visibility
import pytest


def make_vis(fn, params=None, **kw):
    p = params or default_params()
    hm = make_heightmap(fn, **kw)
    grid = hm.grid.coarsen(int(round(p.belief.cell_size / hm.grid.res)))
    return Visibility(hm, grid, p.camera, p.hfov, p.vfov), p


def xy(vis, ids):
    return vis.cx[ids], vis.cy[ids]


def test_base_rotation_flat_is_yaw():
    R = base_rotation(math.pi / 2, 0.0, 0.0)
    np.testing.assert_allclose(R[:, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(R[:, 2], [0, 0, 1], atol=1e-12)


def test_base_rotation_uphill_tilts_nose_up():
    R = base_rotation(0.0, 0.5, 0.0)
    assert R[2, 0] > 0
    np.testing.assert_allclose(np.linalg.det(R), 1.0)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)


def test_flat_matches_2d_wedge():
    vis, p = make_vis(flat)
    v = vis.visible_from(5.0, 10.0, 0.0)
    x, y = xy(vis, v.ids)
    bearing = np.arctan2(y - 10.0, x - 5.0)
    assert len(v) > 100
    assert np.all(np.abs(bearing) <= p.hfov / 2 + 0.1)
    far = np.hypot(x - 5.0 - p.camera.mount_x, y - 10.0)
    assert np.all(far <= p.camera.r_max)
    assert far.max() > p.camera.r_max - 0.3


def test_flat_vertical_fov_gives_min_range():
    vis, p = make_vis(flat)
    v = vis.visible_from(5.0, 10.0, 0.0)
    d = np.hypot(*(np.array(xy(vis, v.ids)) - np.array([[5.0], [10.0]])))
    cam_h = p.camera.mount_z - p.camera.target_height
    r_min_geom = cam_h / math.tan(p.vfov / 2) + p.camera.mount_x
    assert d.min() >= r_min_geom - 0.3


def test_cell_behind_ridge_invisible():
    vis, _ = make_vis(ridge(x0=8.0, height=1.0))
    v = vis.visible_from(5.0, 10.0, 0.0)
    x, y = xy(vis, v.ids)
    behind = (x > 8.6) & (np.abs(y - 10.0) < 1.0)
    assert not behind.any()
    assert ((x < 7.5) & (np.abs(y - 10.0) < 1.0)).any()


def test_opposite_slope_visible():
    def valley(cx, cy):
        return np.maximum(0.0, (cx - 7.0) * 0.3)
    vis, _ = make_vis(valley)
    v = vis.visible_from(5.0, 10.0, 0.0)
    x, _ = xy(vis, v.ids)
    assert (x > 9.0).sum() > 20


def test_steep_uphill_shortens_range():
    def wall(cx, cy):
        return np.maximum(0.0, (cx - 6.0) * 2.0)
    vis_flat, _ = make_vis(flat)
    vis_wall, _ = make_vis(wall)
    reach_flat = vis_flat.cx[vis_flat.visible_from(4.0, 10.0, 0.0).ids].max()
    reach_wall = vis_wall.cx[vis_wall.visible_from(4.0, 10.0, 0.0).ids].max()
    assert reach_wall < reach_flat - 1.0


def test_mount_pitch_down_brings_near_cells():
    p = with_section(default_params(), 'camera', mount_pitch_deg=20.0)
    vis_down, _ = make_vis(flat, p)
    vis_lvl, _ = make_vis(flat)

    def d(vis):
        return np.hypot(vis.cx - 5.0, vis.cy - 10.0)
    near_down = d(vis_down)[vis_down.visible_from(5.0, 10.0, 0.0).ids].min()
    near_lvl = d(vis_lvl)[vis_lvl.visible_from(5.0, 10.0, 0.0).ids].min()
    assert near_down < near_lvl


def test_cells_near_ignores_occlusion():
    vis, _ = make_vis(ridge(x0=8.0, height=1.0))
    pose = vis.camera_pose(5.0, 10.0, 0.0)
    near = vis.cells_near(pose, np.array([[9.5, 10.0]]), 0.3)
    assert len(near) > 0
    assert np.all(np.hypot(vis.cx[near.ids] - 9.5, vis.cy[near.ids] - 10.0) <= 0.3)


@pytest.mark.parametrize('psi', [0.0, math.pi / 2, math.pi, -2.3])
def test_alpha_within_fov(psi):
    vis, p = make_vis(flat)
    v = vis.visible_from(10.0, 10.0, psi)
    half_diag = math.atan(math.hypot(math.tan(p.hfov / 2), math.tan(p.vfov / 2)))
    assert np.all(v.alpha <= half_diag + 1e-6)


def test_frame_margin_excludes_cells_near_edge():
    p = default_params()
    vis0, _ = make_vis(flat, with_section(p, 'camera', frame_margin_deg=0.0))
    vis5, _ = make_vis(flat, p)
    v0 = set(vis0.visible_from(5.0, 10.0, 0.0).ids.tolist())
    v5 = vis5.visible_from(5.0, 10.0, 0.0)
    assert set(v5.ids.tolist()) < v0
    pose = vis5.camera_pose(5.0, 10.0, 0.0)
    _, _, vc = vis5._geometry(pose, v5.ids)
    down = np.degrees(np.arctan2(np.abs(vc[:, 2]), vc[:, 0]))
    side = np.degrees(np.arctan2(np.abs(vc[:, 1]), vc[:, 0]))
    assert down.max() <= math.degrees(p.vfov) / 2 - p.camera.frame_margin_deg + 1e-6
    assert side.max() <= math.degrees(p.hfov) / 2 - p.camera.frame_margin_deg + 1e-6
    near = min(np.hypot(vis0.cx[i] - 5.0, vis0.cy[i] - 10.0) for i in v0)
    near5 = np.hypot(vis5.cx[v5.ids] - 5.0, vis5.cy[v5.ids] - 10.0).min()
    assert near5 > near + 0.1


ROCK = (7.0, 10.0, 0.6, 0.5)


def make_occl_vis(**occlusion):
    p = default_params()
    p = with_section(p, 'occlusion', **occlusion) if occlusion else p
    hm = make_heightmap(flat)
    grid = hm.grid.coarsen(int(round(p.belief.cell_size / hm.grid.res)))
    return Visibility(hm, grid, p.camera, p.hfov, p.vfov, occlusion=p.occlusion), p


def behind_rock(vis, ids):
    x, y = xy(vis, ids)
    x0, y0, half, _ = ROCK
    return (x > x0 + 0.3) & (np.abs(y - y0) < half * (x - 5.0) / (x0 - 5.0) - 0.3)


def rendered_depth(pose, w=160, h=100, f=70.0):
    from probe_search.domain.visibility import DepthImage
    R = np.column_stack([-pose.R[:, 1], -pose.R[:, 2], pose.R[:, 0]])
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u, float)], -1) @ R.T
    o = pose.position
    with np.errstate(divide='ignore', invalid='ignore'):
        t_ground = np.where(rays[..., 2] < 0, -o[2] / rays[..., 2], np.inf)
        x0, y0, half, height = ROCK
        t_wall = (x0 - o[0]) / rays[..., 0]
        wy, wz = o[1] + t_wall * rays[..., 1], o[2] + t_wall * rays[..., 2]
        hit = (t_wall > 0) & (np.abs(wy - y0) <= half) & (wz >= 0) & (wz <= height)
    t = np.where(hit, np.minimum(t_wall, t_ground), t_ground)
    z = t * (rays @ R[:, 2])
    return DepthImage(np.where(np.isfinite(z), z, 0.0), f, f, w / 2, h / 2, o.copy(), R)


def test_depth_image_hides_cells_behind_rock():
    vis, _ = make_occl_vis()
    pose = vis.camera_pose(5.0, 10.0, 0.0)
    v0 = vis.visible(pose)
    v = vis.visible(pose, rendered_depth(pose))
    assert behind_rock(vis, v0.ids).sum() > 10
    assert behind_rock(vis, v.ids[v.frac > 0]).sum() == 0
    assert behind_rock(vis, v.ids).sum() > 10
    x, y = xy(vis, v.ids[v.frac > 0])
    assert ((x < ROCK[0] - 0.3)).sum() > 20
    assert (np.abs(y - 10.0) > 2.5).sum() > 20
    off, _ = make_occl_vis(depth=False)
    assert len(off.visible(pose, rendered_depth(pose))) == len(v0)


def test_obstacle_points_occlude_cells_behind_rock():
    vis, p = make_occl_vis()
    pose = vis.camera_pose(5.0, 10.0, 0.0)
    v0 = vis.visible(pose)
    x0, y0, half, height = ROCK
    ys, zs = np.meshgrid(np.arange(y0 - half, y0 + half + 1e-9, 0.05),
                         np.arange(0.15, height + 1e-9, 0.05))
    pts = np.column_stack([np.full(ys.size, x0), ys.ravel(), zs.ravel()])
    cells = vis.occluders.add(pts, p.occlusion.min_rise)
    assert len(cells) > 0
    assert len(vis.occluders.add(pts, p.occlusion.min_rise)) == 0
    v = vis.visible(pose)
    assert behind_rock(vis, v0.ids).sum() > 10
    assert behind_rock(vis, v.ids).sum() == 0
    x, y = xy(vis, v.ids)
    assert (x < ROCK[0] - 0.3).sum() > 20 and (np.abs(y - 10.0) > 2.5).sum() > 20
    off, _ = make_occl_vis(obstacles=False)
    assert off.occluders is None


def test_views_occlude_matches_full_recompute():
    from probe_search.application.world import build_world
    w = build_world(default_params(), make_heightmap(flat))
    vs, vis = w.views, w.vis
    x0, y0, half, height = ROCK
    ys, zs = np.meshgrid(np.arange(y0 - half, y0 + half + 1e-9, 0.05),
                         np.arange(0.15, height + 1e-9, 0.05))
    cells = vis.occluders.add(np.column_stack([np.full(ys.size, x0), ys.ravel(), zs.ravel()]),
                              0.05)
    g = vis.occluders.grid
    cb = np.unique(w.grid.flat_index(g.origin_x + (cells % g.width + 0.5) * g.res,
                                     g.origin_y + (cells // g.width + 0.5) * g.res))
    occ_xy = np.column_stack([vis.cx[cb], vis.cy[cb]])
    rows = vs.near(occ_xy[:, 0], occ_xy[:, 1], w.params.camera.r_max)
    nnz0 = vs.V.nnz
    assert vs.occlude(vis, rows, occ_xy, w.model) > 0
    assert vs.V.nnz < nnz0
    for v in range(len(vs)):
        ref = vis.visible(vis.camera_pose(vs.xs[v], vs.ys[v], vs.yaws[v]))
        np.testing.assert_array_equal(np.sort(ref.ids), vs.indices[vs.indptr[v]:vs.indptr[v + 1]])


def test_depth_fraction_partial_at_rock_edge():
    vis, _ = make_occl_vis()
    pose = vis.camera_pose(5.0, 10.0, 0.0)
    v = vis.visible(pose, rendered_depth(pose))
    assert v.frac is not None
    assert ((v.frac > 0) & (v.frac < 1)).sum() > 0
    x, y = xy(vis, v.ids)
    assert (v.frac[x < ROCK[0] - 0.3] == 1.0).all()


def test_low_stone_hides_lying_sample_only():
    vis, p = make_occl_vis()
    pose = vis.camera_pose(5.0, 10.0, 0.0)
    ys, zs = np.meshgrid(np.arange(9.5, 10.5 + 1e-9, 0.05), np.arange(0.04, 0.07 + 1e-9, 0.01))
    vis.occluders.add(np.column_stack([np.full(ys.size, 9.0), ys.ravel(), zs.ravel()]),
                      p.occlusion.min_rise)
    v = vis.visible(pose)
    assert v.frac is not None
    x, y = xy(vis, v.ids)
    half = p.occlusion.lying_fraction
    shadow = np.isclose(v.frac, 1.0 - half)
    assert shadow.sum() > 0
    assert (x[shadow] > 9.0).all() and (np.abs(y[shadow] - 10.0) < 1.0).all()
    assert not (v.frac == 0).any()
    assert np.isclose(v.frac[x < 8.8], 1.0).all()


def test_depth_fraction_mixes_sample_heights():
    vis, p = make_occl_vis(lying_fraction=0.25)

    class LowWall:
        def visible(self, pts, margin):
            return pts[:, 2] > 0.05

    ids = vis._cells_in_radius(7.0, 10.0, 1.0)
    f = vis.depth_fraction(ids, LowWall())
    np.testing.assert_allclose(f, 0.75)


def test_views_occlude_low_stone_scales_v():
    from probe_search.application.world import build_world
    w = build_world(default_params(), make_heightmap(flat))
    vs, vis = w.views, w.vis
    ys, zs = np.meshgrid(np.arange(9.5, 10.5 + 1e-9, 0.05), np.arange(0.04, 0.07 + 1e-9, 0.01))
    cells = vis.occluders.add(np.column_stack([np.full(ys.size, 9.0), ys.ravel(), zs.ravel()]),
                              0.05)
    g = vis.occluders.grid
    cb = np.unique(w.grid.flat_index(g.origin_x + (cells % g.width + 0.5) * g.res,
                                     g.origin_y + (cells // g.width + 0.5) * g.res))
    occ_xy = np.column_stack([vis.cx[cb], vis.cy[cb]])
    rows = vs.near(occ_xy[:, 0], occ_xy[:, 1], w.params.camera.r_max)
    nnz0 = vs.V.nnz
    assert vs.occlude(vis, rows, occ_xy, w.model) > 0
    assert vs.V.nnz == nnz0
    assert np.isclose(vs.frac, 1.0 - w.params.occlusion.lying_fraction).any()
    for v in rows:
        ref = vis.visible(vis.camera_pose(vs.xs[v], vs.ys[v], vs.yaws[v]))
        o = np.argsort(ref.ids)
        a, b = vs.indptr[v], vs.indptr[v + 1]
        np.testing.assert_array_equal(ref.ids[o], vs.indices[a:b])
        np.testing.assert_allclose(ref._frac()[o], vs.frac[a:b], atol=1e-6)
