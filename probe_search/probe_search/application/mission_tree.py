from typing import TYPE_CHECKING

from probe_search.application.ports import Status
import py_trees
from py_trees.common import Status as BT

if TYPE_CHECKING:
    from probe_search.application.mission import Mission


class MissionBehaviour(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, m: 'Mission'):
        super().__init__(name)
        self.m = m


class Condition(MissionBehaviour):
    def __init__(self, name: str, m: 'Mission', pred):
        super().__init__(name, m)
        self.pred = pred

    def update(self) -> BT:
        return BT.SUCCESS if self.pred(self.m) else BT.FAILURE


class Timed(MissionBehaviour):
    def initialise(self):
        self.t0 = self.m.now

    @property
    def dt(self) -> float:
        return self.m.now - self.t0

    def restart(self):
        self.t0 = self.m.now


MAX_RECENTERS = 2


def arm_moving(m: 'Mission', t0: float, timeout_attr: str) -> bool:
    return (m.manip.status() == Status.ACTIVE
            and m.now - t0 < getattr(m.p.wrist, timeout_attr))


class MissionOver(MissionBehaviour):
    def update(self) -> BT:
        m = self.m
        if not m.finished and m.elapsed > m.p.mission.t_max:
            m.timeout()
        return BT.SUCCESS if m.finished else BT.FAILURE


class ObservationResult(MissionBehaviour):
    def update(self) -> BT:
        m = self.m
        if m.drive_blocked():
            return BT.RUNNING
        nav = m.watchdog(m.nav.status())
        if m.action is not None and nav in (Status.SUCCEEDED, Status.FAILED):
            m.observation_done(nav == Status.SUCCEEDED)
        return BT.SUCCESS


class Plan(MissionBehaviour):
    def update(self) -> BT:
        self.m.plan_if_due()
        return BT.RUNNING


class DriveToCandidate(MissionBehaviour):
    def initialise(self):
        self.m.state_approach()

    def update(self) -> BT:
        m = self.m
        if m.drive_blocked():
            return BT.RUNNING
        nav = m.watchdog(m.nav.status())
        if m.action is not None and nav == Status.SUCCEEDED:
            return BT.SUCCESS
        if m.action is not None and nav == Status.FAILED:
            m.recovery = 'nawigacja do pozy dojazdu nieudana'
            return BT.FAILURE
        m.plan_if_due()
        return BT.RUNNING


class WristScan(Timed):
    def initialise(self):
        super().initialise()
        self.dwell = False
        self.m.enter_verify()
        self.m.start_scan()

    def update(self) -> BT:
        m = self.m
        if not self.dwell:
            if arm_moving(m, self.t0, 'scan_timeout'):
                return BT.RUNNING
            if m.manip.status() != Status.SUCCEEDED:
                m.event('skan', 'ramię nie dotarło do pozy skanu - ocena z dostępnych klatek')
                return BT.SUCCESS
            self.dwell = True
            self.restart()
        if self.dt < m.SCAN_DWELL:
            return BT.RUNNING
        m.measure_scan(self.t0)
        return BT.SUCCESS


class FrontSettle(Timed):
    def initialise(self):
        super().initialise()
        self.m.enter_verify()

    def update(self) -> BT:
        return BT.RUNNING if self.dt < self.m.SETTLE_TIME else BT.SUCCESS


class MoveIntoReach(MissionBehaviour):
    def initialise(self):
        self.started = self.m.start_reach_move()

    def update(self) -> BT:
        m = self.m
        if not self.started:
            return BT.FAILURE
        if m.drive_blocked():
            return BT.RUNNING
        nav = m.watchdog(m.nav.status())
        if nav == Status.ACTIVE:
            return BT.RUNNING
        if nav != Status.SUCCEEDED:
            m.recovery = 'podjazd w zasięg nieudany'
            return BT.FAILURE
        if not m.target_in_reach():
            m.recovery = 'po podjeździe ŝ wciąż poza R(q)'
            return BT.FAILURE
        return BT.SUCCESS


class Pregrasp(Timed):
    def __init__(self, name: str, m: 'Mission', refine: bool, grasp: bool = False):
        super().__init__(name, m)
        self.refine = refine
        self.grasp = grasp

    def initialise(self):
        super().initialise()
        self.corrections = 0
        self.attempt = 0
        self.recenters = 0
        m = self.m
        if m.pending_report.sample_pose is None:
            self.stage = 'done'
        elif self.grasp and m.moved_since_scan():
            m.event('chwyt', 'łazik ruszył się od skanu - ponowny skan przed chwytem')
            self._rescan()
        else:
            self._pregrasp()

    def _rescan(self):
        self.stage, self.dwell = 'scan', False
        self.restart()
        self.m.start_rescan()

    def _pregrasp(self):
        self.stage = 'move'
        self.restart()
        self.t_ik = self.m.now
        self.m.start_pregrasp()

    def update(self) -> BT:
        m = self.m
        r = m.pending_report
        if self.stage == 'drive':
            if m.drive_blocked():
                return BT.RUNNING
            nav = m.watchdog(m.nav.status())
            if nav == Status.ACTIVE:
                return BT.RUNNING
            self._rescan()
            return BT.RUNNING
        if self.stage == 'scan':
            if not self.dwell:
                if arm_moving(m, self.t0, 'scan_timeout'):
                    return BT.RUNNING
                if m.manip.status() != Status.SUCCEEDED:
                    m.event('chwyt', 'ponowny skan: ramię nie dotarło do pozy skanu')
                    self._pregrasp()
                    return BT.RUNNING
                self.dwell = True
                self.restart()
            if self.dt < m.SCAN_DWELL:
                return BT.RUNNING
            if (not m.rescan_has_detections(self.t0)
                    and self.dt < m.SCAN_DWELL + m.RESCAN_EXTRA_WAIT):
                return BT.RUNNING
            m.measure_rescan(self.t0)
            self.corrections = 0
            self._pregrasp()
            return BT.RUNNING
        if self.stage == 'move':
            if m.manip.solving() and m.now - self.t_ik < m.p.wrist.pregrasp_ik_timeout:
                self.restart()
                return BT.RUNNING
            if arm_moving(m, self.t0, 'pregrasp_timeout'):
                return BT.RUNNING
            r.pregrasp_reached = m.manip.status() == Status.SUCCEEDED
            if not r.pregrasp_reached:
                unreachable = m.manip.pregrasp_unreachable()
                if (self.grasp and not unreachable
                        and (self.recenters == 0
                             or (self.recenters < MAX_RECENTERS and m.recenter_moves()))):
                    self.recenters += 1
                    self.stage = 'drive'
                    m.start_recenter_move()
                    return BT.RUNNING
                if self.grasp and unreachable and m.defer_report():
                    return BT.FAILURE
                return BT.SUCCESS
            if not self.refine:
                return self._start_grasp()
            self.stage = 'refine'
            self.restart()
        if self.stage == 'refine':
            if self.dt < m.REFINE_DWELL:
                return BT.RUNNING
            m.refine_pose(self.t0)
            if m.refine_shifted and self.corrections < m.MAX_REFINE_CORRECTIONS:
                self.corrections += 1
                self._pregrasp()
                return BT.RUNNING
            return self._start_grasp()
        if self.stage == 'grasp':
            if arm_moving(m, self.t0, 'grasp_timeout'):
                return BT.RUNNING
            r.grasped = m.manip.status() == Status.SUCCEEDED
            if r.grasped:
                return BT.SUCCESS
            if self.attempt < m.GRASP_ATTEMPTS:
                m.event('chwyt', f'próba {self.attempt}/{m.GRASP_ATTEMPTS} nieudana - '
                                 'ponowny skan i chwyt')
                self._rescan()
                return BT.RUNNING
            m.event('chwyt', f'nieudany po {self.attempt} próbach - zgłoszenie bez próbki '
                             'w chwytaku')
        return BT.SUCCESS

    def _start_grasp(self) -> BT:
        if not self.grasp:
            return BT.SUCCESS
        self.attempt += 1
        self.m.pending_report.grasp_attempts = self.attempt
        self.stage = 'grasp'
        self.restart()
        self.m.start_grasp()
        return BT.RUNNING


class Reapproach(MissionBehaviour):
    def update(self) -> BT:
        return BT.SUCCESS if self.m.try_reapproach() else BT.FAILURE


class Abandon(MissionBehaviour):
    def update(self) -> BT:
        self.m.abandon(self.m.recovery or 'nieudana obsługa kandydata')
        self.m.recovery = None
        return BT.SUCCESS


class Publish(MissionBehaviour):
    def update(self) -> BT:
        self.m.publish_report()
        return BT.SUCCESS


class ReportSequence(py_trees.composites.Sequence):
    def __init__(self, name: str, m: 'Mission', children):
        super().__init__(name, True, children)
        self.m = m

    def initialise(self):
        self.m.enter_report()


def _seq(name, *children, memory=True):
    return py_trees.composites.Sequence(name, memory, list(children))


def _sel(name, *children, memory=False):
    return py_trees.composites.Selector(name, memory, list(children))


def _report(m: 'Mission'):
    children = []
    if m.manip is not None:
        children.append(Pregrasp('Przed chwytem i chwyt', m, refine=m.p.wrist.grasp,
                                 grasp=m.p.wrist.grasp))
    children.append(Publish('Publikacja zgłoszenia', m))
    return ReportSequence('Zgłoszenie', m, children)


def build_tree(m: 'Mission') -> py_trees.behaviour.Behaviour:
    verify = (WristScan('Skan weryfikujący', m) if m.manip is not None
              else FrontSettle('Ustalenie się kamery przedniej', m))
    pursue = _seq('Kandydat → zgłoszenie',
                  DriveToCandidate('Dojazd do kandydata', m),
                  verify,
                  Condition('P_rep ≥ τ_n?', m, lambda m: m.report_certain()),
                  _sel('Zasięg',
                       Condition('ŝ ∈ R(q)?', m, lambda m: m.in_reach),
                       MoveIntoReach('Podjazd w zasięg', m),
                       memory=True),
                  _report(m))
    candidate = _seq(
        'Kandydat',
        Condition('Śledzony kandydat?', m, lambda m: m.target is not None),
        _sel('Obsługa kandydata',
             pursue,
             Reapproach('Podejście z innej strony', m),
             Abandon('Porzucenie kandydata', m)),
        memory=False)
    search = _seq('Przeszukiwanie',
                  ObservationResult('Wynik obserwacji', m),
                  Plan('Planowanie', m),
                  memory=False)
    return _sel('Misja', MissionOver('Koniec misji?', m), candidate, search)


def tree_ascii(root, show_status: bool = True) -> str:
    return py_trees.display.unicode_tree(root, show_status=show_status)
