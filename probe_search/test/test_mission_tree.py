from conftest import flat, make_heightmap
from harness import FakeManip, FakeNav, ListReporter, wrist_pose_above
import numpy as np
from probe_search.application.mission import Mission, State
from probe_search.application.ports import Frame, SamplePose, Status
from probe_search.application.world import build_world
from probe_search.domain.params import from_dict
from probe_search.domain.report_rule import in_workspace
from probe_search.domain.strategies import make_strategy
import pytest

SAMPLE = (10.0, 10.0)
DT = 0.1


def params(**wrist):
    return from_dict({'views': {'vp_step': 2.0},
                      'mission': {'use_wrist': True}, 'wrist': wrist})


@pytest.fixture(scope='module')
def world():
    return build_world(params(), make_heightmap(flat))


class ScriptedManip(FakeManip):
    def __init__(self, duration=1.0, fail=(), hang=(), fail_first=None):
        super().__init__(duration)
        self.fail, self.hang = fail, hang
        self.fail_first = dict(fail_first or {})

    def tick(self, dt):
        name = self.calls[-1][0] if self.calls else ''
        if self.st != Status.ACTIVE or name in self.hang:
            return
        self.t_left -= dt
        if self.t_left <= 0:
            failed = name in self.fail or self.fail_first.get(name, 0) > 0
            if self.fail_first.get(name, 0) > 0:
                self.fail_first[name] -= 1
            self.st = Status.FAILED if failed else Status.SUCCEEDED


class Run:
    def __init__(self, world, manip, p=None, p_sample=0.99, offset=0.0):
        p = p or params()
        world.params = p
        world.views.ok[:] = True
        rp = p.report
        d = rp.workspace_root_x + 0.5 * (rp.workspace_r_min + 0.72)
        self.q = (SAMPLE[0] - d - offset, SAMPLE[1], 0.0)
        assert in_workspace(self.q, [SAMPLE[0]], [SAMPLE[1]], rp)[0] == (offset == 0.0)
        self.nav = FakeNav(self.q)
        self.manip = manip
        self.rep = ListReporter()
        self.m = Mission(world, make_strategy(p), self.nav, self.rep, manip=manip)
        self.t = 0.0
        self.sample = np.array([SAMPLE[0], SAMPLE[1], 0.0])
        self.step()
        while self.m.arm_busy():
            self.step()
        m = self.m
        m.belief.set_p(int(m.belief.grid.flat_index(*SAMPLE)), p_sample)
        m._plan()
        assert m.target is not None, m.events
        self.nav.q = list(self.q)
        self.nav.st = Status.SUCCEEDED
        self.nav.goal = None

    def step(self, sample_seen=True, seen_close=None, local=False):
        self.manip.tick(DT)
        if self.m.state in (State.VERIFY, State.REPORT):
            x, y = SAMPLE
            close = self.m.state == State.REPORT
            seen = sample_seen if seen_close is None or not close else seen_close
            dets, poses = np.empty((0, 3)), []
            if seen:
                dets = self.sample[None, :].copy()
                ax = np.array([0.0, 1.0, 0.0])
                poses = [SamplePose(self.sample.copy(), ax, self.sample.copy() if local else None,
                                    ax if local else None)]
            pose = wrist_pose_above(x, y, 0.0, height=0.3 if close else 0.6)
            self.m.on_wrist_frame(Frame(self.t, pose, dets, poses))
        self.m.step(self.t, self.q)
        self.t += DT

    def until_report(self, t_max=120.0, **kw):
        while not self.rep.reports and self.t < t_max:
            self.step(**kw)
        return self.rep.reports

    def kinds(self):
        return [c[0] for c in self.manip.calls]


def test_scan_pregrasp_grasp_publish(world):
    r = Run(world, ScriptedManip())
    reports = r.until_report()
    assert len(reports) == 1
    assert r.kinds() == ['stow', 'scan', 'pregrasp', 'grasp', 'stow']
    assert reports[0].pregrasp_reached and reports[0].grasped
    assert r.m.state == State.SEARCH and r.m.target is None


def test_refine_shift_repeats_pregrasp_once(world):
    r = Run(world, ScriptedManip())
    while 'pregrasp' not in r.kinds():
        r.step()
    r.sample[0] += 0.03
    reports = r.until_report()
    assert r.kinds() == ['stow', 'scan', 'pregrasp', 'pregrasp', 'grasp', 'stow']
    assert reports[0].x == pytest.approx(SAMPLE[0] + 0.03, abs=1e-6)
    assert r.manip.calls[3][1].position[0] == pytest.approx(SAMPLE[0] + 0.03, abs=1e-6)


def test_certain_sample_out_of_reach_moves_into_reach(world):
    r = Run(world, ScriptedManip(), offset=0.25)
    while not r.rep.reports and r.t < 120.0:
        r.nav.tick(DT)
        r.q = tuple(r.nav.q)
        r.step()
    kinds = [e.kind for e in r.m.events]
    assert 'podjazd w zasięg' in kinds and 'ponowne podejście' not in kinds, kinds
    assert r.kinds() == ['stow', 'scan', 'scan', 'pregrasp', 'grasp', 'stow']
    assert any('ponowny skan' in e.detail for e in r.m.events)
    assert in_workspace(r.rep.reports[0].robot, [SAMPLE[0]], [SAMPLE[1]], r.m.p.report)[0]


def test_close_measurements_fused_by_median(world):
    r = Run(world, ScriptedManip())
    while 'pregrasp' not in r.kinds():
        r.step()
    r.sample[0] = SAMPLE[0] + 0.03
    while r.kinds().count('pregrasp') < 2:
        r.step()
    r.sample[0] = SAMPLE[0]
    reports = r.until_report()
    assert r.kinds() == ['stow', 'scan', 'pregrasp', 'pregrasp', 'pregrasp', 'grasp', 'stow']
    assert r.manip.calls[3][1].position[0] == pytest.approx(SAMPLE[0] + 0.03, abs=1e-6)
    assert r.manip.calls[4][1].position[0] == pytest.approx(SAMPLE[0] + 0.015, abs=1e-6)
    assert r.manip.calls[5][1].position[0] == pytest.approx(SAMPLE[0], abs=1e-6)
    assert reports[0].x == pytest.approx(SAMPLE[0], abs=1e-6)


def test_true_sample_not_rejected_by_empty_close_frames(world):
    p = from_dict({'views': {'vp_step': 2.0}, 'mission': {'use_wrist': True},
                   'report': {'thresholds': [0.95, 0.95, 0.95]}})
    r = Run(world, ScriptedManip(), p, p_sample=0.7)
    before = None
    while not r.rep.reports and r.t < 120.0:
        r.step(seen_close=False)
        if r.m.state == State.REPORT and before is None:
            before = float(r.m.belief.p.max())
    assert len(r.rep.reports) == 1
    assert float(r.m.belief.p.max()) >= before - 1e-9 or r.m.reports


def test_failed_grasp_still_reports(world):
    from probe_search.application.mission import GRASP_ATTEMPTS
    r = Run(world, ScriptedManip(fail=('grasp',)))
    reports = r.until_report(t_max=300.0)
    assert len(reports) == 1 and reports[0].pregrasp_reached and not reports[0].grasped
    assert reports[0].grasp_attempts == GRASP_ATTEMPTS
    assert r.kinds().count('grasp') == GRASP_ATTEMPTS
    assert r.kinds().count('scan') == GRASP_ATTEMPTS
    assert any('nieudany po' in e.detail for e in r.m.events)


def test_missed_grasp_retried_after_rescan(world):
    r = Run(world, ScriptedManip(fail_first={'grasp': 1}))
    while 'grasp' not in r.kinds():
        r.step()
    r.sample[0] += 0.02
    reports = r.until_report()
    assert r.kinds() == ['stow', 'scan', 'pregrasp', 'grasp', 'scan', 'pregrasp', 'grasp',
                         'stow']
    assert reports[0].grasped and reports[0].grasp_attempts == 2
    assert reports[0].x == pytest.approx(SAMPLE[0] + 0.02, abs=1e-6)
    assert r.manip.calls[5][1].position[0] == pytest.approx(SAMPLE[0] + 0.02, abs=1e-6)


def test_failed_pregrasp_reports_without_grasp(world):
    r = Run(world, ScriptedManip(fail=('pregrasp',)))
    reports = r.until_report()
    assert 'grasp' not in r.kinds()
    assert not reports[0].pregrasp_reached and not reports[0].grasped


def test_unreachable_pregrasp_reapproaches_and_keeps_report(world):
    class Unreachable(ScriptedManip):
        def pregrasp_unreachable(self):
            return True

    r = Run(world, Unreachable(fail=('pregrasp',)))
    reports = r.until_report(t_max=400.0)
    assert any(e.kind == 'ponowne podejście' and 'nieosiągalna' in e.detail
               for e in r.m.events), r.m.events
    assert not any('podjazd na' in e.detail for e in r.m.events)
    assert len(reports) == 1
    assert not reports[0].pregrasp_reached and not reports[0].grasped


def test_grasp_disabled(world):
    r = Run(world, ScriptedManip(), params(grasp=False))
    reports = r.until_report()
    assert r.kinds() == ['stow', 'scan', 'pregrasp', 'stow']
    assert reports[0].pregrasp_reached and not reports[0].grasped


def test_scan_timeout_evaluates_available_frames(world):
    r = Run(world, ScriptedManip(hang=('scan',)), params(scan_timeout=3.0))
    reports = r.until_report()
    assert any('nie dotarło' in e.detail for e in r.m.events)
    assert len(reports) == 1


def test_uncertain_sample_reapproaches_then_abandons(world):
    r = Run(world, ScriptedManip(), p_sample=0.7)
    b = r.m.belief
    k = int(b.grid.flat_index(*SAMPLE))
    keep = b.ell[k]
    b.ell[b.active] = -12.0
    b.ell[k] = keep
    while r.t < 200.0 and not any(e.kind == 'porzucenie' for e in r.m.events):
        r.nav.tick(DT)
        r.q = tuple(r.nav.q)
        r.step(sample_seen=False)
    kinds = [e.kind for e in r.m.events]
    assert not r.rep.reports
    assert 'weryfikacja' in kinds and 'porzucenie' in kinds, kinds
    assert r.m.target is None and r.m.state == State.SEARCH


def test_tree_renders_with_statuses(world):
    r = Run(world, ScriptedManip())
    r.step()
    txt = r.m.tree_ascii()
    for name in ('Misja', 'Dojazd do kandydata', 'Skan weryfikujący', 'Podjazd w zasięg',
                 'Zgłoszenie', 'Podejście z innej strony', 'Przeszukiwanie'):
        assert name in txt


def test_no_new_approach_to_weak_candidate(world):
    p = params()
    world.params = p
    world.views.ok[:] = True
    for mass, approach in ((0.08, False), (0.5, True)):
        m = Mission(world, make_strategy(p), FakeNav((9.0, 10.0, 0.0)), ListReporter(),
                    manip=ScriptedManip())
        m.q = (9.0, 10.0, 0.0)
        m.belief.set_p(int(m.belief.grid.flat_index(10.1, 10.1)), mass)
        m._plan()
        assert (m.target is not None) == approach, (mass, m.events)


def test_no_report_without_wrist_detection(world):
    r = Run(world, ScriptedManip(), p_sample=0.99999)
    while r.t < 60.0 and 'ponowne podejście' not in [e.kind for e in r.m.events]:
        r.nav.tick(DT)
        r.q = tuple(r.nav.q)
        r.step(sample_seen=False)
    assert not r.rep.reports
    assert any('brak detekcji z nadgarstka' in e.detail for e in r.m.events), r.m.events


def test_failed_pregrasp_recenters_rescans_and_grasps(world):
    from probe_search.application.ports import ReachGoal
    r = Run(world, ScriptedManip(fail_first={'pregrasp': 1}))
    while not r.rep.reports and r.t < 120.0:
        r.nav.tick(DT)
        r.q = tuple(r.nav.q)
        r.step()
    assert r.kinds() == ['stow', 'scan', 'pregrasp', 'scan', 'pregrasp', 'grasp', 'stow']
    assert r.rep.reports[0].pregrasp_reached and r.rep.reports[0].grasped
    reach = ReachGoal(SAMPLE[0], SAMPLE[1], r.m.p.report, direct=True, center=True)
    assert abs(reach.polar(r.rep.reports[0].robot)[0] - reach.mid) <= 0.03
    assert any('podjazd na' in e.detail for e in r.m.events)


def test_slow_pregrasp_ik_does_not_eat_motion_timeout(world):
    class SlowIK(ScriptedManip):
        def solving(self):
            return (self.st == Status.ACTIVE and self.calls[-1][0] == 'pregrasp'
                    and self.t_left > 0.5)

    r = Run(world, SlowIK(duration=6.0), params(pregrasp_timeout=3.0))
    while not r.rep.reports and r.t < 120.0:
        r.step()
    assert r.kinds() == ['stow', 'scan', 'pregrasp', 'grasp', 'stow'], r.kinds()
    assert r.rep.reports[0].pregrasp_reached and r.rep.reports[0].grasped


def test_second_recenter_only_on_new_reach_hint(world):
    class Hinted(ScriptedManip):
        def __init__(self, **k):
            super().__init__(**k)
            self.hints, self.hint = iter((None, 0.48, 0.70)), None

        def pregrasp(self, sample):
            self.hint = next(self.hints, 0.48)
            super().pregrasp(sample)

        def reach_hint(self):
            return self.hint

    r = Run(world, Hinted(fail=('pregrasp',)))
    while not r.rep.reports and r.t < 300.0:
        r.nav.tick(DT)
        r.q = tuple(r.nav.q)
        r.step()
    moves = [e for e in r.m.events if 'podjazd na' in e.detail]
    assert len(moves) == 2, r.m.events
    assert not r.rep.reports[0].grasped


def test_empty_rescan_after_move_aims_in_map_frame(world):
    r = Run(world, ScriptedManip(), offset=0.25)
    while not r.rep.reports and r.t < 120.0:
        r.nav.tick(DT)
        r.q = tuple(r.nav.q)
        rescan = r.kinds().count('scan') >= 2
        r.step(sample_seen=not rescan, local=True)
    assert r.kinds() == ['stow', 'scan', 'scan', 'pregrasp', 'grasp', 'stow']
    assert any('ramce mapy' in e.detail for e in r.m.events)
    grasp = [c for c in r.manip.calls if c[0] == 'grasp'][0][1]
    assert grasp.local_position is None and grasp.position is not None
