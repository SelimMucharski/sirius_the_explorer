from conftest import flat, make_heightmap
import numpy as np
from probe_search.application.world import build_world
from probe_search.domain.params import from_dict
from probe_search.domain.strategies import make_strategy
from probe_search.domain.strategies.base import OBSERVE, PlanningContext
import pytest

PARAMS = from_dict({'views': {'vp_step': 2.0}})


@pytest.fixture(scope='module')
def world():
    return build_world(PARAMS, make_heightmap(flat))


def ctx_for(world, belief, q, params=PARAMS):
    return PlanningContext(q, belief, world.views, world.travel,
                           world.travel.drive_times(q[0], q[1]), [], params)


def blob(world, belief, x, y, r, p):
    cx, cy = world.grid.centers()
    belief.ell[np.hypot(cx - x, cy - y) < r] = np.log(p / (1.0 - p))


def strategy(name, **planner):
    return make_strategy(from_dict({'planner': {'strategy': name, **planner}}))


def scene(world, near_p=0.1):
    b = world.new_belief()
    b.ell[:] = -12.0
    blob(world, b, 3.0, 10.0, 1.0, near_p)
    for y in (6.0, 10.0, 14.0):
        blob(world, b, 16.0, y, 1.0, 0.1)
    return b


def test_depth_one_is_greedy(world):
    b = scene(world)
    q = (7.0, 10.0, 0.0)
    a = strategy('greedy', defer_cost=False).choose(ctx_for(world, b, q))
    h = strategy('horizon', horizon_depth=1).choose(ctx_for(world, b, q))
    assert a.kind == h.kind == OBSERVE
    assert a.view == h.view
    assert abs(a.value - h.value) < 1e-9 * a.value


def test_horizon_skips_small_detour_for_cluster(world):
    b = scene(world)
    q = (7.0, 10.0, 0.0)
    a = strategy('greedy').choose(ctx_for(world, b, q))
    h = strategy('horizon').choose(ctx_for(world, b, q))
    assert a.x < q[0]
    assert h.x > q[0] + 3.0


def test_sequence_does_not_count_area_twice(world):
    b = world.new_belief()
    b.ell[:] = -12.0
    blob(world, b, 12.0, 10.0, 1.0, 0.02)
    s = strategy('horizon')
    c = ctx_for(world, b, (7.0, 10.0, 0.0))
    node = s._plan(c)
    single = s._plan(c, first=node.views[0])
    assert len(node.views) == 3 and len(set(node.views)) == 3
    one = strategy('horizon', horizon_depth=1)._plan(c, first=node.views[0])
    assert node.gain - one.gain < one.gain
    assert single.value == pytest.approx(node.value)


def test_value_of_matches_choice(world):
    b = scene(world)
    s = strategy('horizon')
    c = ctx_for(world, b, (7.0, 10.0, 0.0))
    a = s.choose(c)
    assert s.value_of(c, a) == pytest.approx(a.value, rel=0.01)
    assert s.value_of(c, a) >= a.value * (1.0 - 1e-9)


@pytest.mark.parametrize('depth', [2, 5])
def test_configurable_depth(world, depth):
    b = scene(world)
    s = strategy('horizon', horizon_depth=depth)
    c = ctx_for(world, b, (7.0, 10.0, 0.0))
    node = s._plan(c)
    a = s.choose(c)
    assert len(node.views) == depth and len(set(node.views)) == depth
    assert len(a.plan) == depth
    assert a.view == node.views[0]


def two_patches(world, near_p, far_p):
    b = world.new_belief()
    b.ell[:] = -12.0
    blob(world, b, 5.5, 10.0, 0.5, near_p)
    blob(world, b, 17.0, 10.0, 1.5, far_p)
    return b


def test_follow_time_weighted_by_expected_detections(world):
    s = strategy('greedy', defer_cost=False)
    c = ctx_for(world, two_patches(world, 0.05, 0.02), (7.0, 10.0, 0.0))
    S, gain, T, _, _, t_follow = s._observe_scores(c)
    ok = np.isfinite(S) & (gain > 0)
    np.testing.assert_allclose(S[ok], gain[ok] / (T[ok] + gain[ok] * t_follow[ok]))


def test_deferral_finishes_nearby_patch_first(world):
    c = ctx_for(world, two_patches(world, 0.05, 0.02), (7.0, 10.0, 0.0))
    assert strategy('greedy', defer_cost=False).choose(c).x > 12.0
    s = strategy('greedy')
    a = s.choose(c)
    assert a.x < 8.0
    assert s.value_of(c, a) == pytest.approx(a.value)


def test_deferral_ignores_small_leftover(world):
    c = ctx_for(world, two_patches(world, 0.01, 0.02), (7.0, 10.0, 0.0))
    assert strategy('greedy').choose(c).x > 12.0
