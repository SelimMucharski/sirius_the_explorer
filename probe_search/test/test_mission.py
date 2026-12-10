import math

from conftest import flat, make_heightmap
from harness import FakeManip, FakeNav, ListReporter, run_mission, ToyDetector
import numpy as np
from probe_search.application.mission import Mission, State
from probe_search.application.ports import Status
from probe_search.application.world import build_world
from probe_search.domain.params import from_dict
from probe_search.domain.strategies import make_strategy
import pytest

PROBES = [(5.0, 15.0), (15.0, 5.0), (16.0, 16.0)]
START = (2.0, 2.0, 0.0)


def params(**sections):
    base = {'views': {'vp_step': 2.0}, 'mission': {'use_wrist': False}}
    for k, v in sections.items():
        base.setdefault(k, {}).update(v)
    return from_dict(base)


@pytest.fixture(scope='module')
def world():
    return build_world(params(), make_heightmap(flat))


def correct(reports, probes, eps=0.35):
    left = list(probes)
    n = 0
    for r in reports:
        d = [math.hypot(r.x - px, r.y - py) for px, py in left]
        if d and min(d) < eps:
            left.pop(int(np.argmin(d)))
            n += 1
    return n


def make_mission(world, p, manip=None, seed=0, fa_scale=1.0):
    world.params = p
    world.views.ok[:] = True
    nav = FakeNav(START)
    rep = ListReporter()
    m = Mission(world, make_strategy(p), nav, rep, manip=manip)
    det = ToyDetector(world.vis, world.model, PROBES, np.random.default_rng(seed), fa_scale)
    return m, nav, rep, det


def test_greedy_finds_all_samples(world):
    m, nav, rep, det = make_mission(world, params())
    t = run_mission(m, nav, det, dt=0.5)
    assert m.state == State.DONE, m.events[-5:]
    assert len(rep.reports) == 3
    assert correct(rep.reports, PROBES) == 3
    assert t < 1800


def test_greedy_with_wrist_scan_and_pregrasp(world):
    p = params(mission={'use_wrist': True})
    manip = FakeManip(duration=3.0)
    m, nav, rep, det = make_mission(world, p, manip)
    wrist = ToyDetector(world.wrist_vis, world.wrist_model, PROBES, np.random.default_rng(1))
    run_mission(m, nav, det, manip=manip, wrist_det=wrist, dt=0.5)
    assert correct(rep.reports, PROBES) == 3
    kinds = [c[0] for c in manip.calls]
    assert kinds.count('scan') >= 3 and kinds.count('pregrasp') >= 3
    assert kinds.count('grasp') == 3
    assert all(r.pregrasp_reached and r.grasped for r in rep.reports)
    assert all(r.sample_pose is not None for r in rep.reports)


def test_wrist_approach_stops_once_sample_is_in_reach(world):
    from probe_search.domain.report_rule import in_workspace
    p = params(mission={'use_wrist': True})
    manip = FakeManip(duration=3.0)
    m, nav, rep, det = make_mission(world, p, manip)
    wrist = ToyDetector(world.wrist_vis, world.wrist_model, PROBES, np.random.default_rng(1))
    at_scan = []
    scan = manip.scan

    def scan_and_record(x, y, dz):
        at_scan.append((tuple(nav.q), x, y))
        scan(x, y, dz)
    manip.scan = scan_and_record
    run_mission(m, nav, det, manip=manip, wrist_det=wrist, dt=0.1)
    assert len(rep.reports) == 3
    for r in rep.reports:
        assert in_workspace(r.robot, [r.x], [r.y], p.report)[0]
    dist = [math.hypot(x - q[0], y - q[1]) for q, x, y in at_scan]
    assert max(dist) > p.candidates.approach_distance + 0.02, dist


@pytest.mark.parametrize('strategy', ['meander', 'frontier', 'chase', 'horizon'])
def test_baselines_complete(world, strategy):
    m, nav, rep, det = make_mission(world, params(planner={'strategy': strategy}))
    run_mission(m, nav, det, dt=0.5)
    assert correct(rep.reports, PROBES) >= 2, m.events[-8:]


def test_false_candidate_is_abandoned(world):
    m, nav, rep, det = make_mission(world, params(), fa_scale=0.0)
    det.probes = np.empty((0, 2))
    c = int(m.belief.grid.flat_index(6.1, 2.1))
    m.belief.set_p(c, 0.7)
    m.p = from_dict({'views': {'vp_step': 2.0}, 'mission': {'use_wrist': False, 't_max': 120.0}})
    run_mission(m, nav, det, dt=0.5, t_max=120.0)
    kinds = [e.kind for e in m.events]
    assert 'akcja' in kinds
    assert not rep.reports
    assert m.belief.p[c] < 0.05


def test_watchdog_breaks_endless_navigation(world):
    m, nav, rep, det = make_mission(world, params(), fa_scale=0.0)
    det.probes = np.empty((0, 2))
    cx, cy = nav.q[0], nav.q[1] - 1.0
    phase = [math.pi / 2]

    def circle(dt):
        phase[0] += 0.05 * dt
        nav.q[0], nav.q[1] = cx + math.cos(phase[0]), cy + math.sin(phase[0])
    nav.tick = circle
    run_mission(m, nav, det, dt=0.5, t_max=400.0)
    kinds = [e.detail for e in m.events if e.kind == 'nawigacja']
    assert any('przerwana' in d for d in kinds)
    assert len(nav.goals) >= 2


def test_stuck_rover_backs_up_and_blocks_place():
    w = build_world(params(), make_heightmap(flat))
    m, nav, rep, det = make_mission(w, params(), fa_scale=0.0)
    det.probes = np.empty((0, 2))
    state = {'k': 0}

    def slipping(dt):
        if nav.st == Status.ACTIVE and not nav.backups:
            state['k'] += 1
            nav.q[0] += 0.3 if state['k'] % 2 else -0.3
    nav.tick = slipping
    trav0 = int(w.travel.traversable.sum())
    run_mission(m, nav, det, dt=0.5, t_max=120.0)
    kinds = [e.kind for e in m.events]
    assert 'utknięcie' in kinds, kinds
    assert nav.backups and nav.backups[0] == pytest.approx(0.8)
    assert int(w.travel.traversable.sum()) < trav0
    assert len(m.stuck_points) >= 1
    i = kinds.index('utknięcie')
    assert 'akcja' in kinds[i + 1:]


def test_repeated_failures_in_place_trigger_recovery():
    w = build_world(params(), make_heightmap(flat))
    m, nav, rep, det = make_mission(w, params(), fa_scale=0.0)
    det.probes = np.empty((0, 2))
    nav.fail = lambda goal: not nav.backups
    run_mission(m, nav, det, dt=0.5, t_max=60.0)
    kinds = [e.kind for e in m.events]
    assert 'utknięcie' in kinds, kinds
    assert nav.backups and nav.backups[0] == pytest.approx(0.8)
    assert kinds[:kinds.index('utknięcie')].count('nawigacja') == 3
    assert len(m.stuck_points) == 1


def test_recovery_retraces_own_track_then_turns_in_place():
    from probe_search.application.mission import RETRACE_DIST
    w = build_world(params(), make_heightmap(flat))
    m, nav, rep, det = make_mission(w, params(), fa_scale=0.0)
    det.probes = np.empty((0, 2))
    t, q = 0.0, [2.0, 10.0, 0.0]
    for _ in range(30):
        m.step(t, tuple(q))
        t += 0.5
        q[0] += 0.1
    nav.q = list(q)
    m._recover(q[0], q[1], 'test')
    assert not nav.backups and len(nav.retraces) == 1
    pts = nav.retraces[0]
    assert math.dist(pts[-1], q[:2]) >= RETRACE_DIST
    assert all(abs(p[1] - 10.0) < 1e-9 and p[0] < q[0] for p in pts)
    assert [p[0] for p in pts] == sorted((p[0] for p in pts), reverse=True)
    m._backing = False
    m._recover(q[0], q[1], 'test')
    assert len(nav.rotations) == 1 and len(nav.retraces) == 1 and not nav.backups
    ev = [e.detail for e in m.events if e.kind == 'utknięcie']
    assert 'powrót po śladzie' in ev[0] and 'obrót w miejscu' in ev[1], ev


def test_score_factor_follows_erc_rules():
    from probe_search.domain.params import MissionParams
    f = MissionParams().score_factor
    assert [f(t) for t in (0, 450, 451, 750, 1000, 1350, 1351, 1800)] == \
        [1.0, 1.0, 0.9, 0.9, 0.8, 0.7, 0.6, 0.6]


@pytest.mark.parametrize('strategy', ['meander', 'frontier'])
def test_baselines_start_next_pass_after_coverage(world, strategy):
    one = params(planner={'strategy': strategy, 'coverage_passes': 1})
    m, nav, rep, det = make_mission(world, one)
    det.probes = np.empty((0, 2))
    run_mission(m, nav, det, dt=1.0)
    assert m.state == State.DONE and m.elapsed < 1800.0, m.events[-3:]
    m, nav, rep, det = make_mission(world, params(planner={'strategy': strategy}))
    det.probes = np.empty((0, 2))
    run_mission(m, nav, det, dt=1.0)
    assert m.strategy.coverage_pass >= 2, m.events[-3:]


def test_no_progress_while_driving_triggers_recovery():
    from probe_search.application.mission import STALL_WINDOW
    w = build_world(params(), make_heightmap(flat))
    m, nav, rep, det = make_mission(w, params(), fa_scale=0.0)
    det.probes = np.empty((0, 2))
    nav.v = 0.0
    run_mission(m, nav, det, dt=0.5, t_max=STALL_WINDOW + 20.0)
    stuck = [e for e in m.events if e.kind == 'utknięcie']
    assert stuck and 'brak postępu' in stuck[0].detail, [e.kind for e in m.events]
    assert STALL_WINDOW <= stuck[0].t <= STALL_WINDOW + 10.0


def test_new_obstacle_on_route_resends_waypoints():
    from probe_search.application.mission import REROUTE_MIN_DIST
    from probe_search.domain.strategies.base import OBSERVE
    w = build_world(params(), make_heightmap(flat))
    m, nav, rep, det = make_mission(w, params(), fa_scale=0.0)
    det.probes = np.empty((0, 2))
    tr = w.travel
    hit = {}
    move = nav.tick

    def tick(dt):
        move(dt)
        r, a = m._route, m.action
        if hit or r is None or a is None or a.kind != OBSERVE or len(r[5]) < 2 \
                or nav.st != Status.ACTIVE:
            return
        x, y, _, _, _, via = r
        if math.hypot(x - nav.q[0], y - nav.q[1]) <= REROUTE_MIN_DIST + 1.5:
            return
        bx, by = via[-1]
        if math.hypot(x - bx, y - by) < 1.0:
            return
        hit['goal'], hit['n'] = (x, y), len(nav.goals)
        hit['mask'] = np.hypot(tr.cx - bx, tr.cy - by) <= 0.5
        m.on_obstacles(hit['mask'])
    nav.tick = tick
    run_mission(m, nav, det, dt=0.5, t_max=300.0)
    assert hit, 'brak trasy z punktami pośrednimi'
    ev = [e for e in m.events if e.kind == 'trasa']
    assert ev and 'nowych punktów pośrednich' in ev[0].detail, [e.kind for e in m.events]
    assert len(nav.goals) > hit['n'] and nav.goals[hit['n']][:2] == pytest.approx(hit['goal'])
    tr.set_obstacles(hit['mask'])
    assert not tr.points_blocked(nav.vias[hit['n']] + [hit['goal']])


def test_immobilized_rover_ends_mission():
    from probe_search.application.mission import IMMOBILE_RECOVERIES, STALL_WINDOW
    w = build_world(params(), make_heightmap(flat))
    m, nav, rep, det = make_mission(w, params(), fa_scale=0.0)
    det.probes = np.empty((0, 2))
    nav.v = 0.0

    def stuck(log):
        def move(*a):
            log.append(a)
            nav.goal, nav.st = None, Status.SUCCEEDED
        return move
    nav.back_up, nav.rotate = stuck(nav.backups), stuck(nav.rotations)
    run_mission(m, nav, det, dt=0.5, t_max=(IMMOBILE_RECOVERIES + 2) * (STALL_WINDOW + 10.0))
    assert m.state == State.IMMOBILIZED, [e.detail for e in m.events[-3:]]
    assert len(m.stuck_points) == IMMOBILE_RECOVERIES
    assert len(nav.backups) == IMMOBILE_RECOVERIES // 2
    assert len(nav.rotations) == (IMMOBILE_RECOVERIES - 1) // 2
    assert any(e.kind == 'koniec' and 'unieruchomiony' in e.detail for e in m.events)


def test_frame_with_depth_keeps_belief_behind_rock():
    from probe_search.application.ports import Frame
    from test_visibility import behind_rock, rendered_depth
    w = build_world(params(), make_heightmap(flat))
    m, nav, rep, det = make_mission(w, params(), fa_scale=0.0)
    m.step(0.0, (5.0, 10.0, 0.0))
    pose = w.vis.camera_pose(5.0, 10.0, 0.0)
    p0 = m.belief.p.copy()
    m.on_front_frame(Frame(0.1, pose, np.empty((0, 3)), [], rendered_depth(pose)))
    seen = w.vis.visible(pose).ids
    hidden = seen[behind_rock(w.vis, seen)]
    front = seen[w.vis.cx[seen] < 6.5]
    assert len(hidden) > 10 and len(front) > 10
    np.testing.assert_allclose(m.belief.p[hidden], p0[hidden])
    assert (m.belief.p[front] < p0[front]).all()


def test_obstacle_points_recompute_nearby_views():
    from probe_search.application.mission import VIEWS_PER_STEP
    w = build_world(params(), make_heightmap(flat))
    m, nav, rep, det = make_mission(w, params(), fa_scale=0.0)
    m.step(0.0, START)
    nnz0 = w.views.V.nnz
    ys, zs = np.meshgrid(np.arange(9.4, 10.6, 0.05), np.arange(0.15, 0.5, 0.05))
    m.on_obstacle_points(np.column_stack([np.full(ys.size, 7.0), ys.ravel(), zs.ravel()]))
    t = 0.0
    for _ in range(len(w.views) // VIEWS_PER_STEP + 2):
        t += 0.2
        m.step(t, START)
    assert not len(m._occ_rows)
    assert w.views.V.nnz < nnz0


def test_densest_cluster_ignores_outlier_group():
    from probe_search.application.mission import densest_cluster
    from probe_search.application.ports import SamplePose
    true = [SamplePose(np.array([1.0 + 0.005 * i, 2.0, 0.05]), np.array([0, 0, 1.0]))
            for i in range(5)]
    other = [SamplePose(np.array([1.15, 2.0, 0.03]), np.array([0, 0, 1.0])) for _ in range(4)]
    got = densest_cluster(true + other, (1.08, 2.0), 0.03)
    assert len(got) == 5 and all(abs(p.position[0] - 1.01) < 0.02 for p in got)


def test_onto_ground_plane_removes_range_error():
    from probe_search.application.mission import onto_ground_plane, WRIST_DET_HEIGHT
    from probe_search.application.ports import SamplePose
    cam = np.array([0.0, 0.0, 0.5])
    true = np.array([0.5, 0.0, WRIST_DET_HEIGHT[True]])
    far = cam + 1.1 * (true - cam)
    sp = onto_ground_plane(SamplePose(far, np.array([0, 0, 1.0])), cam, lambda x, y: 0.0)
    np.testing.assert_allclose(sp.position, true, atol=1e-9)
    flat = SamplePose(np.array([2.0, 0.0, 0.45]), np.array([0, 0, 1.0]))
    assert onto_ground_plane(flat, cam, lambda x, y: 0.0) is flat
