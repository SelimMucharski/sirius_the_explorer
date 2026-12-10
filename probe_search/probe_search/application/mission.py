from dataclasses import dataclass, field, replace
from enum import IntEnum
import math
from typing import Callable, List, Optional

import numpy as np
from probe_search.application.mission_tree import build_tree, tree_ascii
from probe_search.application.ports import (
    Frame, Manipulator, Navigator, ReachGoal, Report, Reporter, SamplePose, Status)
from probe_search.application.world import SearchWorld
from probe_search.domain.candidates import (
    attach_approach_poses, Candidate, find_candidates, match_candidate)
from probe_search.domain.report_rule import (
    check_report, DZ_FLAT, in_workspace, reach_ring_width, threshold, workspace_polar,
    workspace_r_max, workspace_r_min)
from probe_search.domain.strategies.base import (
    Action, APPROACH, OBSERVE, PlanningContext, Strategy)


class State(IntEnum):
    SEARCH = 0
    APPROACH = 1
    VERIFY = 2
    REPORT = 3
    DONE = 4
    TIMEOUT = 5
    IMMOBILIZED = 6


@dataclass
class Event:
    t: float
    kind: str
    detail: str


@dataclass
class Target:
    x: float
    y: float
    mass: float
    app_yaw: float = 0.0
    goal: tuple = (0.0, 0.0, 0.0)
    goal_for: tuple = (0.0, 0.0)
    excluded: List[float] = field(default_factory=list)
    attempts: int = 0
    reach_move: bool = False
    raw: bool = False
    fallback: Optional['Report'] = None


TRACK_RADIUS = 1.0
RAW_MERGE = 0.5
RETARGET_DISTANCE = 0.3
SETTLE_TIME = 1.5
SCAN_DWELL = 2.0
RESCAN_MOVE = 0.02
RESCAN_TURN = math.radians(1.0)
GRASP_ATTEMPTS = 3
RESCAN_EXTRA_WAIT = 4.0
BLOCK_RADIUS = 0.5
UNBLOCK_MARGIN = 0.2
STOW_TIMEOUT = 20.0
STOW_RETRIES = 3
ARM_OUT_REACH_MOVE = 0.5
NAV_TIMEOUT_FACTOR = 3.0
NAV_TIMEOUT_MARGIN = 60.0
NAV_NEAR_ENOUGH = 1.0
STUCK_WINDOW = 30.0
STUCK_PATH = 3.0
STUCK_NET = 0.5
STUCK_BACKUP = 0.8
TRAIL_STEP = 0.2
TRAIL_MAX = 300
RETRACE_DIST = 1.0
RETRACE_MIN = 0.5
RETRACE_MAX_PATH = 4.0
RECOVERY_TURN = math.pi / 2
STALL_WINDOW = 60.0
STALL_NET = 0.5
FAILS_IN_PLACE = 3
FAIL_WINDOW = 30.0
FAIL_NET = 0.3
STUCK_BLOCK_RADIUS = 0.8
IMMOBILE_RECOVERIES = 10
IMMOBILE_RADIUS = 1.0
REROUTE_PERIOD = 5.0
REROUTE_MIN_DIST = 2.0
VIEWS_PER_STEP = 60
VIEW_COOLDOWN = 60.0
VIEW_COOLDOWN_RADIUS = 0.6
WRIST_POSE_MAX_AGE = 5.0
REFINE_DWELL = 1.5
REFINE_TOL = 0.01
UPRIGHT_AXIS_Z = 0.7
CLUSTER_RADIUS = 0.03
WRIST_DET_HEIGHT = {True: 0.03, False: 0.015}
MAX_REFINE_CORRECTIONS = 2


def onto_ground_plane(sp: SamplePose, cam, ground_z) -> SamplePose:
    a = np.asarray(sp.axis, float)
    upright = abs(float(a[2])) / max(float(np.linalg.norm(a)), 1e-9) > UPRIGHT_AXIS_Z
    cam = np.asarray(cam, float)
    d = np.asarray(sp.position, float) - cam
    if d[2] > -0.3 * float(np.linalg.norm(d)):
        return sp
    p = np.asarray(sp.position, float)
    for _ in range(2):
        g = ground_z(p[0], p[1])
        if g is None or not math.isfinite(g):
            return sp
        t = (g + WRIST_DET_HEIGHT[upright] - cam[2]) / d[2]
        if not 0.5 < t < 2.0:
            return sp
        p = cam + t * d
    shift = p - sp.position
    local = None if sp.local_position is None else sp.local_position + shift
    return replace(sp, position=p, local_position=local)


def densest_cluster(poses, xy, radius: float):
    P = np.array([p.position[:2] for p in poses])
    d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    count = (d <= radius).sum(axis=1)
    dist = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1])
    k = int(np.lexsort((dist, -count))[0])
    return [p for p, ok in zip(poses, d[k] <= radius) if ok]


class Mission:
    SETTLE_TIME = SETTLE_TIME
    SCAN_DWELL = SCAN_DWELL
    GRASP_ATTEMPTS = GRASP_ATTEMPTS
    RESCAN_EXTRA_WAIT = RESCAN_EXTRA_WAIT
    REFINE_DWELL = REFINE_DWELL
    MAX_REFINE_CORRECTIONS = MAX_REFINE_CORRECTIONS

    def __init__(self, world: SearchWorld, strategy: Strategy, nav: Navigator,
                 reporter: Reporter, manip: Optional[Manipulator] = None,
                 log: Optional[Callable[[str], None]] = None, prior_weights=None):
        self.w = world
        self.p = world.params
        self.strategy = strategy
        self.nav = nav
        self.reporter = reporter
        self.manip = manip if self.p.mission.use_wrist else None
        self._log = log or (lambda msg: None)
        self._prior = world.prior(prior_weights)
        self.belief = world.new_belief(prior_weights)
        self.state = State.SEARCH
        self.action: Optional[Action] = None
        self.target: Optional[Target] = None
        self.n_reported = 0
        self.reports: List[Report] = []
        self.events: List[Event] = []
        self.blocked: List[tuple] = []
        self.t0 = None
        self.now = 0.0
        self.q = (0.0, 0.0, 0.0)
        self.detail = ''
        self.recovery: Optional[str] = None
        self._in_reach = False
        self.pending_report: Optional[Report] = None
        self.refine_shifted = False
        self._close_poses: List[SamplePose] = []
        self._replan = True
        self._last_plan = -math.inf
        self._stowing_since = None
        self._stow_tries = 0
        self._arm_out = False
        self._carrying = False
        self._wrist_poses: List[tuple] = []
        self._wrist_seen: List[tuple] = []
        self._still_sp = None
        self._scan_q = None
        self._report_decision = None
        self._pending_goal = None
        self._nav_t0 = 0.0
        self._track: List[tuple] = []
        self._backing = False
        self._trail: List[tuple] = []
        self.stuck_points: List[tuple] = []
        self._route = None
        self._occ_cells: List[np.ndarray] = []
        self._occ_t = -math.inf
        self._occ_rows = np.empty(0, np.int64)
        self._occ_xy = np.empty((0, 2))
        self._last_reroute = -math.inf
        self._fails: List[tuple] = []
        self._odo = 0.0
        self._odo_goal = 0.0
        self.frames = {'front': 0, 'wrist': 0}
        self._view_until = np.full(len(world.views), -np.inf)
        self._raw: List[list] = []
        self.tree = build_tree(self)
        self.tick: Callable[[], None] = self.tree.tick_once

    @property
    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else self.now - self.t0

    @property
    def finished(self) -> bool:
        return self.state in (State.DONE, State.TIMEOUT, State.IMMOBILIZED)

    def event(self, kind: str, detail: str):
        self.events.append(Event(self.elapsed, kind, detail))
        self.detail = detail
        self._log(f'[{self.elapsed:7.1f} s] {kind}: {detail}')

    def _finish(self, state: State, reason: str):
        self.state = state
        self.nav.cancel()
        self.event('koniec', f'{reason} (zgłoszenia: {self.n_reported})')

    def timeout(self):
        self._finish(State.TIMEOUT, 'przekroczono T_max')

    def tree_ascii(self, show_status: bool = True) -> str:
        return tree_ascii(self.tree, show_status)

    def _known(self, dets: np.ndarray, cam_xy, model) -> np.ndarray:
        if not self.reports or len(dets) == 0:
            return np.zeros(len(dets), bool)
        rep = np.array([[r.x, r.y] for r in self.reports])
        r_det = np.hypot(dets[:, 0] - cam_xy[0], dets[:, 1] - cam_xy[1])
        radius = self.p.report.clear_radius + 2.0 * model.sigma(r_det)
        d = np.hypot(dets[:, None, 0] - rep[None, :, 0], dets[:, None, 1] - rep[None, :, 1])
        return (d <= radius[:, None]).any(axis=1)

    def _apply_frame(self, f: Frame, vis, model) -> float:
        dets = np.asarray(f.detections, float).reshape(-1, 3)[:, :2]
        dets = dets[~self._known(dets, f.camera.position[:2], model)]
        v = vis.visible(f.camera, f.depth)
        if len(dets):
            radius = float(model.sigma(vis.cam.r_max)) * self.p.belief.detection_window_sigmas
            v = v.union(vis.cells_near(f.camera, dets, radius))
        res = self.belief.update(v, dets, f.camera.position[:2], model=model)
        if res.max_ell_gain > 1.0:
            self._replan = True
        self._last_dets = dets
        return res.max_ell_gain

    def on_front_frame(self, f: Frame):
        if self.finished or self._carrying:
            return
        self.frames['front'] += 1
        dets = np.asarray(f.detections, float).reshape(-1, 3)[:, :2]
        cells = self.w.grid.flat_index(dets[:, 0], dets[:, 1]) if len(dets) else []
        p0 = [float(self.belief.p[k]) if k >= 0 else np.nan for k in cells]
        self._apply_frame(f, self.w.vis, self.w.model)
        if len(dets):
            cam = f.camera.position
            self._log(f'[{self.elapsed:7.1f} s] detekcja przednia: ' + '; '.join(
                f'({x:.2f}, {y:.2f}) r={math.hypot(x - cam[0], y - cam[1]):.1f} m, '
                f'p {a:.4f} -> {float(self.belief.p[k]) if k >= 0 else np.nan:.4f}'
                for (x, y), k, a in zip(dets, cells, p0))
                + (f'; znane {int(self._known(dets, cam[:2], self.w.model).sum())}'
                   if self.reports else ''))
        if self.strategy.uses_raw_detections:
            self._note_raw(self._last_dets)

    def _note_raw(self, dets: np.ndarray):
        for x, y in dets:
            if any(math.hypot(x - b[0], y - b[1]) < BLOCK_RADIUS
                   for b in self.blocked if b[3] > self.now):
                continue
            near = [r for r in self._raw if math.hypot(x - r[0], y - r[1]) < RAW_MERGE]
            if near:
                r = near[0]
                r[0] = (r[0] * r[2] + x) / (r[2] + 1)
                r[1] = (r[1] * r[2] + y) / (r[2] + 1)
                r[2] += 1
            else:
                self._raw.append([float(x), float(y), 1])
                self._replan = True

    def _drop_raw(self, x: float, y: float):
        self._raw = [r for r in self._raw if math.hypot(r[0] - x, r[1] - y) >= TRACK_RADIUS]

    def _raw_candidates(self) -> List[Candidate]:
        out = []
        p, g = self.belief.p, self.w.grid
        for x, y, _ in self._raw:
            i = int(g.flat_index(x, y))
            c = Candidate(np.empty(0, np.int64), float(p[i]) if i >= 0 else 0.0, x, y,
                          float(p[i]) if i >= 0 else 0.0, raw=True)
            out.append(attach_approach_poses(c, self.w.travel, self.p.candidates,
                                             distance=self._approach_distance(),
                                             ring=self._ring(c) if self.manip else None))
        return out

    def on_wrist_frame(self, f: Frame):
        gated = bool(self.finished or self._carrying
                     or self.state not in (State.VERIFY, State.REPORT) or self._stowing_since)
        self._wrist_seen = [w for w in self._wrist_seen if f.stamp - w[0] <= 60.0] + [
            (f.stamp, len(f.poses), gated)]
        if gated:
            return
        self.frames['wrist'] += 1
        if self.state == State.VERIFY:
            self._apply_frame(f, self.w.wrist_vis, self.w.wrist_model)
        poses = f.poses
        if f.base_z is not None:
            hm, (bx, by) = self.w.heightmap, self.q[:2]
            h0 = float(hm.height_at(bx, by))

            def ground_z(x, y):
                return f.base_z + float(hm.height_at(x, y)) - h0
            poses = [onto_ground_plane(sp, f.camera.position, ground_z) for sp in poses]
        self._wrist_poses = [(f.stamp, sp) for sp in poses] + [
            wp for wp in self._wrist_poses if f.stamp - wp[0] <= WRIST_POSE_MAX_AGE]

    def _candidates(self) -> List[Candidate]:
        cands = find_candidates(self.belief, self.p.candidates)
        self.blocked = [b for b in self.blocked if b[3] > self.now]
        out = []
        for c in cands:
            blk = [b for b in self.blocked if math.hypot(c.x - b[0], c.y - b[1]) < BLOCK_RADIUS]
            if blk and c.mass < min(max(b[2] for b in blk) + UNBLOCK_MARGIN, 0.99):
                continue
            out.append(attach_approach_poses(c, self.w.travel, self.p.candidates,
                                             distance=self._approach_distance(),
                                             ring=self._ring(c) if self.manip else None))
        return out

    def _ring(self, c: Candidate):
        hm = self.w.heightmap

        def width(xs, ys):
            dz = np.asarray(hm.height_at(c.x, c.y) - hm.height_at(xs, ys), float) + DZ_FLAT
            return reach_ring_width(self.p.report, np.where(np.isfinite(dz), dz, DZ_FLAT))
        return width

    def _approach_distance(self, into_reach: bool = False) -> float:
        cp = self.p.candidates
        return cp.approach_distance if self.manip is not None or into_reach \
            else cp.front_verify_distance

    def _context(self) -> PlanningContext:
        drive = self.w.travel.drive_times(self.q[0], self.q[1])
        return PlanningContext(self.q, self.belief, self.w.views, self.w.travel, drive,
                               self._candidates(), self.p, self.elapsed, self.n_reported,
                               [(b[0], b[1]) for b in self.blocked],
                               self._view_until > self.now,
                               self._raw_candidates() if self.strategy.uses_raw_detections
                               else [])

    def _cool_down(self, a: Action):
        v = self.w.views
        near = ((np.hypot(v.xs - a.x, v.ys - a.y) <= VIEW_COOLDOWN_RADIUS)
                & (np.abs((v.yaws - a.yaw + math.pi) % (2 * math.pi) - math.pi) < 0.1))
        if a.view >= 0:
            near[a.view] = True
        self._view_until[near] = self.now + VIEW_COOLDOWN

    @staticmethod
    def _same(a: Action, b: Action) -> bool:
        if a.kind != b.kind:
            return False
        if a.kind == OBSERVE:
            return a.view == b.view if a.view >= 0 else (a.x, a.y) == (b.x, b.y)
        return (a.candidate is not None and b.candidate is not None
                and a.candidate.distance_to(b.candidate.x, b.candidate.y) < TRACK_RADIUS)

    def _preempts(self, best: Action, ctx: PlanningContext) -> bool:
        if self.action is None:
            return True
        if self._same(best, self.action):
            return False
        cur = self.strategy.value_of(ctx, self.action)
        return cur <= 0 or best.value > cur * (1.0 + self.p.planner.hysteresis)

    def plan_if_due(self):
        if (self._replan or self.action is None
                or self.now - self._last_plan >= self.p.planner.replan_period):
            self._plan()

    def _plan(self):
        if self.finished:
            return
        self._replan = False
        self._last_plan = self.now
        ctx = self._context()
        if self.target is not None:
            self._track_target(ctx)
            if self.target is None:
                return
        ctx = self._approachable(ctx)
        best = self.strategy.choose(ctx)
        if best is not None and not (math.isfinite(best.time) and best.value > 0):
            best = None
        if best is None:
            if self.action is None and self.target is None:
                self._finish(State.DONE, 'brak sensownych akcji '
                             f'(masa beliefu {self.belief.mass():.3f})')
            return
        if not self._preempts(best, ctx):
            return
        self._execute(best)

    def _approachable(self, ctx: PlanningContext) -> PlanningContext:
        t, p_min = self.target, self.p.candidates.p_approach_min
        cands = [c for c in ctx.candidates if c.mass >= p_min or (
            t is not None and c.distance_to(t.x, t.y) < TRACK_RADIUS)]
        return ctx if len(cands) == len(ctx.candidates) else replace(ctx, candidates=cands)

    def _execute(self, a: Action):
        self.action = a
        if a.kind == APPROACH:
            c = a.candidate
            self.target = Target(c.x, c.y, c.mass, a.yaw, (a.x, a.y, a.yaw), (c.x, c.y),
                                 raw=c.raw)
            self.state = State.APPROACH
        else:
            self.target = None
            self.state = State.SEARCH
        reach = (self._reach_goal(a.candidate.x, a.candidate.y, base_xy=(a.x, a.y))
                 if a.kind == APPROACH else None)
        self._go(a.x, a.y, a.yaw, precise=a.kind == APPROACH, reach=reach)
        self.event('akcja', a.detail)

    def observation_done(self, reached: bool):
        a = self.action
        if not reached:
            self.strategy.on_failed(a)
            if a.view >= 0:
                self.w.views.ok[a.view] = False
            self.event('nawigacja', 'nieudana - poza wykluczona')
            self._fails = [f for f in self._fails if self.now - f[0] <= FAIL_WINDOW] + [
                (self.now, self.q[0], self.q[1])]
            if len(self._fails) >= FAILS_IN_PLACE and math.hypot(
                    self._fails[-1][1] - self._fails[0][1],
                    self._fails[-1][2] - self._fails[0][2]) <= FAIL_NET:
                self._recover(self.q[0], self.q[1],
                              f'{len(self._fails)} nieudane nawigacje w '
                              f'{self.now - self._fails[0][0]:.0f} s bez ruchu')
                self._fails = []
        else:
            self.strategy.on_reached(a)
            self._cool_down(a)
        self.action = None
        self._replan = True

    def watchdog(self, nav: Status) -> Status:
        a = self.action
        if a is None or nav != Status.ACTIVE:
            return nav
        if self._stuck():
            return Status.FAILED
        limit = NAV_TIMEOUT_FACTOR * a.time + NAV_TIMEOUT_MARGIN
        if self.now - self._nav_t0 <= limit:
            return nav
        self.nav.cancel()
        dist = math.hypot(self.q[0] - a.x, self.q[1] - a.y)
        ok = a.kind == OBSERVE and dist <= NAV_NEAR_ENOUGH
        moved = self._odo - self._odo_goal
        self.event('nawigacja', f'przerwana po {self.now - self._nav_t0:.0f} s '
                   f'(limit {limit:.0f} s), {dist:.2f} m od celu, przejechane {moved:.1f} m '
                   f'(przewidywany czas {a.time:.0f} s) - '
                   f'{"uznana za osiągniętą" if ok else "nieudana"}')
        return Status.SUCCEEDED if ok else Status.FAILED

    def _stuck(self) -> bool:
        tr = [p for p in self._track if p[0] >= self._nav_t0]
        if not tr or tr[-1][0] - tr[0][0] < STUCK_WINDOW:
            return False
        path = tr[-1][3] - tr[0][3]
        net = math.hypot(tr[-1][1] - tr[0][1], tr[-1][2] - tr[0][2])
        if path < STUCK_PATH or net > STUCK_NET:
            return self._stalled(tr)
        x = float(np.median([p[1] for p in tr]))
        y = float(np.median([p[2] for p in tr]))
        self._recover(x, y, f'droga {path:.1f} m, przesunięcie {net:.2f} m w '
                            f'{STUCK_WINDOW:.0f} s')
        return True

    def _stalled(self, tr) -> bool:
        if self.now - self._nav_t0 < STALL_WINDOW:
            return False
        w = [p for p in tr if p[0] >= tr[-1][0] - STALL_WINDOW]
        if not w or w[-1][0] - w[0][0] < 0.9 * STALL_WINDOW:
            return False
        xs, ys = [p[1] for p in w], [p[2] for p in w]
        if max(math.hypot(x - xs[0], y - ys[0]) for x, y in zip(xs, ys)) > STALL_NET:
            return False
        self._recover(float(np.median(xs)), float(np.median(ys)),
                      f'brak postępu: przesunięcie ≤ {STALL_NET} m w {STALL_WINDOW:.0f} s jazdy')
        return True

    def _recover(self, x, y, why: str):
        n = self.w.travel.block(x, y, STUCK_BLOCK_RADIUS)
        v = self.w.views
        self.w.views.ok[np.hypot(v.xs - x, v.ys - y) <= STUCK_BLOCK_RADIUS] = False
        self.stuck_points.append((x, y))
        same = 0
        for sx, sy in reversed(self.stuck_points):
            if math.hypot(sx - self.stuck_points[-1][0], sy - self.stuck_points[-1][1]) \
                    > IMMOBILE_RADIUS:
                break
            same += 1
        if same >= IMMOBILE_RECOVERIES:
            self.event('utknięcie', f'w ({x:.2f}, {y:.2f}): {why}')
            self._finish(State.IMMOBILIZED, f'łazik unieruchomiony: {same} kolejnych odzyskań '
                         f'w promieniu {IMMOBILE_RADIUS} m')
            return
        self.nav.cancel()
        how = self._escape(x, y, same)
        self._backing = True
        self._track = []
        self.event('utknięcie', f'w ({x:.2f}, {y:.2f}): {why} - {how}, '
                   f'{n} komórek wyłączonych z grafu przejezdności')

    def _escape(self, x, y, same: int) -> str:
        if same % 2 == 0:
            angle = RECOVERY_TURN if (same // 2) % 2 else -RECOVERY_TURN
            self.nav.rotate(angle)
            return f'obrót w miejscu o {math.degrees(angle):.0f}°'
        pts = self._retrace_points(x, y)
        if pts:
            path = sum(math.dist(a, b) for a, b in zip([self.q[:2]] + pts[:-1], pts))
            self.nav.retrace(pts)
            return (f'powrót po śladzie {path:.1f} m do ({pts[-1][0]:.2f}, {pts[-1][1]:.2f})')
        self.nav.back_up(STUCK_BACKUP)
        return f'cofanie {STUCK_BACKUP} m (brak śladu)'

    def _retrace_points(self, x, y) -> List[tuple]:
        q = self.q[:2]
        pts, path, last, cut = [], 0.0, q, None
        for i in range(len(self._trail) - 1, -1, -1):
            p = self._trail[i]
            path += math.dist(last, p)
            last = p
            if path > RETRACE_MAX_PATH:
                break
            if math.dist(p, q) >= 0.3:
                pts.append(p)
                cut = i
            if math.dist(p, (x, y)) >= RETRACE_DIST:
                break
        if not pts or math.dist(pts[-1], (x, y)) < RETRACE_MIN:
            return []
        del self._trail[cut + 1:]
        return pts

    def state_approach(self):
        self.state = State.APPROACH

    def _track_target(self, ctx: PlanningContext):
        t = self.target
        c = match_candidate(ctx.candidates, t.x, t.y, TRACK_RADIUS)
        if t.raw and (c is None or c.mass < self.p.candidates.p_abandon):
            return
        if c is None or c.mass < self.p.candidates.p_abandon:
            self.abandon('kandydat zanikł' if c is None else f'P_k spadło do {c.mass:.2f}')
            return
        t.x, t.y, t.mass = c.x, c.y, c.mass
        self.action.candidate = c
        if math.hypot(c.x - t.goal_for[0], c.y - t.goal_for[1]) > RETARGET_DISTANCE:
            self._send_approach(c, ctx)

    def _send_approach(self, c: Candidate, ctx: PlanningContext = None) -> bool:
        t = self.target
        reach = self.manip is not None or t.reach_move
        attach_approach_poses(c, self.w.travel, self.p.candidates, t.excluded,
                              distance=self._approach_distance(t.reach_move),
                              ring=self._ring(c) if reach else None)
        ctx = ctx or self._context()
        a = ctx.approach_action(c, self.action.value if self.action else 0.0)
        if a is None:
            return False
        t.app_yaw, t.goal, t.goal_for = a.yaw, (a.x, a.y, a.yaw), (c.x, c.y)
        self.action = a
        self._go(a.x, a.y, a.yaw, precise=True,
                 reach=self._reach_goal(c.x, c.y, stop_early=t.attempts == 0,
                                        base_xy=(a.x, a.y)))
        self.event('dojazd', f'cel ({a.x:.2f}, {a.y:.2f}, {math.degrees(a.yaw):.0f}°) '
                   f'do ŝ=({c.x:.2f}, {c.y:.2f}) P_k={c.mass:.2f}')
        return True

    def try_reapproach(self) -> bool:
        t = self.target
        why = self.recovery or 'nieudana obsługa kandydata'
        t.attempts += 1
        if t.attempts > self.p.report.max_verify_attempts:
            self.recovery = f'{why}; wyczerpano podejścia'
            return False
        t.excluded.append(t.app_yaw)
        t.reach_move = False
        c = match_candidate(find_candidates(self.belief, self.p.candidates), t.x, t.y,
                            TRACK_RADIUS) or Candidate(np.empty(0, np.int64), t.mass, t.x, t.y,
                                                       t.mass)
        c.x, c.y = t.x, t.y
        self.state = State.APPROACH
        self._stow()
        if not self._send_approach(c):
            self.recovery = f'{why}; brak innej pozy dojazdu'
            return False
        self.event('ponowne podejście', why)
        self.recovery = None
        return True

    def defer_report(self) -> bool:
        t = self.target
        if t is None or t.attempts >= self.p.report.max_verify_attempts:
            return False
        t.fallback = t.fallback or self.pending_report
        self.recovery = 'pozycja przed chwytem nieosiągalna'
        return True

    def start_reach_move(self) -> bool:
        t = self.target
        why = self.recovery
        t.reach_move = True
        self.state = State.APPROACH
        if self.manip is None or self._reach_shift(t.x, t.y) > ARM_OUT_REACH_MOVE:
            self._stow()
        else:
            why = f'{why}; ramię zostaje nad próbką'
        if self.manip is not None:
            t.goal_for = (t.x, t.y)
            reach = ReachGoal(t.x, t.y, self.p.report, True, dz=self._dz(t.x, t.y))
            self._go(*self.q, precise=True, reach=reach)
        elif not self._send_approach(Candidate(np.empty(0, np.int64), t.mass, t.x, t.y,
                                               t.mass)):
            self.recovery = f'{why}; brak pozy w zasięgu ramienia'
            return False
        self.event('podjazd w zasięg', why)
        return True

    def _reach_shift(self, x, y) -> float:
        rp = self.p.report
        r, bearing = (float(v[0]) for v in workspace_polar(self.q, [x], [y], rp))
        if abs(bearing) > math.radians(rp.workspace_half_angle_deg - rp.reach_angle_margin_deg):
            return math.inf
        r_max = float(workspace_r_max(rp, self._dz(x, y))) - rp.reach_margin
        r_min = float(workspace_r_min(rp, self._dz(x, y))) + rp.reach_margin
        return max(r - r_max, r_min - r, 0.0)

    def start_recenter_move(self):
        r = self.pending_report
        hint = self.manip.reach_hint()
        reach = ReachGoal(r.x, r.y, self.p.report, direct=True, dz=self._dz(r.x, r.y),
                          center=True, r_target=hint)
        self.manip_stop_carry()
        self._go(*self.q, precise=True, reach=reach)
        rr, b = reach.polar(self.q)
        self.event('chwyt', f'pozycja przed chwytem nieosiągnięta przy {rr:.2f} m, '
                            f'{math.degrees(b):.0f}° - podjazd na {reach.mid:.2f} m')

    def recenter_moves(self) -> bool:
        hint = self.manip.reach_hint()
        if hint is None:
            return False
        r = self.pending_report
        reach = ReachGoal(r.x, r.y, self.p.report, direct=True, dz=self._dz(r.x, r.y),
                          center=True, r_target=hint)
        return not reach.contains(self.q)

    def manip_stop_carry(self):
        self._carrying = False

    def target_in_reach(self) -> bool:
        t = self.target
        return bool(in_workspace(self.q, [t.x], [t.y], self.p.report, dz=self._dz(t.x, t.y))[0])

    def abandon(self, why: str):
        t = self.target
        if t is not None and t.fallback is not None:
            self.event('zgłoszenie odłożone', f'{why} - publikacja bez chwytu')
            self.nav.cancel()
            self.pending_report, t.fallback = t.fallback, None
            self.publish_report()
            return
        if t is not None:
            self.blocked.append((t.x, t.y, t.mass, self.now + self.p.candidates.block_time))
            self._drop_raw(t.x, t.y)
        self.event('porzucenie', why)
        self.target = None
        self.action = None
        self.state = State.SEARCH
        self.nav.cancel()
        self._pending_goal = None
        self._stow()
        self._replan = True

    def _go(self, x, y, yaw, precise=False, reach=None):
        if self._stowing_since is not None or self._backing:
            self._pending_goal = (x, y, yaw, precise, reach)
        else:
            self._pending_goal = None
            self._nav_t0 = self.now
            self._odo_goal = self._odo
            self._send(x, y, yaw, precise, reach)

    def drive_blocked(self) -> bool:
        if self.arm_busy():
            return True
        if self._backing:
            if self.nav.status() == Status.ACTIVE:
                return True
            self._backing = False
        if self._pending_goal is None:
            return False
        x, y, yaw, precise, reach = self._pending_goal
        self._send(x, y, yaw, precise, reach)
        self._pending_goal = None
        self._nav_t0 = self.now
        self._odo_goal = self._odo
        return True

    def _dz(self, x, y, base_xy=None) -> float:
        bx, by = base_xy if base_xy is not None else self.q[:2]
        hm = self.w.heightmap
        dz = float(hm.height_at(x, y) - hm.height_at(bx, by)) + DZ_FLAT
        return dz if math.isfinite(dz) else DZ_FLAT

    def _reach_goal(self, x, y, stop_early=True, base_xy=None) -> Optional[ReachGoal]:
        t = self.target
        if self.manip is None and not (t is not None and t.reach_move):
            return None
        return ReachGoal(x, y, self.p.report, stop_early=stop_early,
                         dz=self._dz(x, y, base_xy))

    def _send(self, x, y, yaw, precise, reach):
        via = self._via(x, y)
        self._route = (x, y, yaw, precise, reach, via)
        self.nav.go_to(x, y, yaw, precise, via, reach)

    def on_obstacle_points(self, points: np.ndarray):
        occ = self.w.vis.occluders
        if occ is None or self.finished:
            return
        cells = occ.add(np.asarray(points, float).reshape(-1, 3), self.p.occlusion.min_rise)
        if len(cells):
            self._occ_cells.append(cells)

    def _update_views(self):
        occ, vs = self.w.vis.occluders, self.w.views
        if occ is None:
            return
        if self._occ_cells and self.now - self._occ_t >= self.p.occlusion.update_period:
            self._occ_t = self.now
            cells = np.unique(np.concatenate(self._occ_cells))
            self._occ_cells = []
            g = occ.grid
            xs = g.origin_x + (cells % g.width + 0.5) * g.res
            ys = g.origin_y + (cells // g.width + 0.5) * g.res
            cb = np.unique(self.w.grid.flat_index(xs, ys))
            cb = cb[cb >= 0]
            xs, ys = self.w.vis.cx[cb], self.w.vis.cy[cb]
            rows = vs.near(xs, ys, self.p.camera.r_max)
            self._occ_rows = np.union1d(self._occ_rows, rows)
            self._occ_xy = np.vstack([self._occ_xy, np.column_stack([xs, ys])])
            self._log(f'przesłanianie: {len(cells)} komórek z nowym wierzchem przeszkody, '
                      f'{len(self._occ_rows)} póz obserwacji do sprawdzenia')
        if len(self._occ_rows):
            rows, self._occ_rows = self._occ_rows[:VIEWS_PER_STEP], self._occ_rows[VIEWS_PER_STEP:]
            n = vs.occlude(self.w.vis, rows, self._occ_xy, self.w.model)
            if n:
                self._replan = True
            if not len(self._occ_rows):
                self._occ_xy = np.empty((0, 2))

    def on_obstacles(self, mask):
        travel = self.w.travel
        if not travel.set_obstacles(mask):
            return
        r, a = self._route, self.action
        if (r is None or a is None or self.finished or self._backing
                or self._pending_goal is not None or self.nav.status() != Status.ACTIVE
                or self.now - self._last_reroute < REROUTE_PERIOD):
            return
        x, y, yaw, precise, reach, via = r
        if math.hypot(x - self.q[0], y - self.q[1]) <= REROUTE_MIN_DIST:
            return
        if via:
            i = int(np.argmin([math.hypot(vx - self.q[0], vy - self.q[1]) for vx, vy in via]))
            via = via[i:]
        if not travel.points_blocked(list(via) + [(x, y)]):
            return
        self._last_reroute = self.now
        if a.kind == OBSERVE and travel.obstacle_at(x, y):
            self.nav.cancel()
            self.action = None
            self._replan = True
            self.event('trasa', f'przeszkoda w pozie obserwacji ({x:.2f}, {y:.2f}) - akcja '
                       'porzucona')
            return
        if self._via(x, y) == r[5]:
            return
        self._send(x, y, yaw, precise, reach)
        self.event('trasa', f'przeszkoda na trasie do ({x:.2f}, {y:.2f}) - '
                   f'{len(self._route[5])} nowych punktów pośrednich')

    def _via(self, x, y):
        return self.w.travel.waypoints(self.q[0], self.q[1], x, y)

    def _stow(self):
        if self.manip is not None and self._arm_out:
            self.manip.stow()
            self._stowing_since = self.now
            self._stow_tries = 0
            self._arm_out = False

    def arm_busy(self) -> bool:
        if self._stowing_since is None:
            return False
        st = self.manip.status()
        if st == Status.ACTIVE and self.now - self._stowing_since < STOW_TIMEOUT:
            return True
        if st != Status.SUCCEEDED:
            if self._stow_tries < STOW_RETRIES:
                self._stow_tries += 1
                self.event('ramię', f'pozycja transportowa nieosiągnięta - ponowienie '
                                    f'{self._stow_tries}/{STOW_RETRIES}')
                self.manip.stow()
                self._stowing_since = self.now
                return True
            self._stowing_since = None
            self._finish(State.IMMOBILIZED, 'ramię nie wróciło do pozycji transportowej '
                                            f'po {STOW_RETRIES} ponowieniach')
            return True
        self._stowing_since = None
        self._carrying = False
        return False

    def _sample_pose_near(self, x, y) -> Optional[SamplePose]:
        best, d_best = None, self.p.wrist.match_radius
        for _, sp in self._wrist_poses:
            d = math.hypot(sp.position[0] - x, sp.position[1] - y)
            if d <= d_best:
                best, d_best = sp, d
        return best

    def _still_pose(self, x, y, since: float):
        near = [p for t, p in self._wrist_poses if t >= since and math.hypot(
            p.position[0] - x, p.position[1] - y) <= self.p.wrist.match_radius]
        if not near:
            return None, 0
        near = densest_cluster(near, (x, y), CLUSTER_RADIUS)
        med = np.median([p.position for p in near], axis=0)
        best = min(near, key=lambda p: float(np.linalg.norm(p.position - med)))
        local = None
        if all(p.local_position is not None for p in near):
            local = np.median([p.local_position for p in near], axis=0)
        return SamplePose(med, best.axis, local, best.local_axis), len(near)

    def enter_verify(self):
        self.state = State.VERIFY
        self._still_sp = None
        t = self.target
        t.raw = False
        if self.manip is None:
            self.event('weryfikacja', f'kamera przednia ŝ=({t.x:.2f}, {t.y:.2f})')

    def start_scan(self):
        t = self.target
        hm = self.w.heightmap
        dz = float(hm.height_at(t.x, t.y) - hm.height_at(self.q[0], self.q[1]))
        self.manip.scan(t.x, t.y, dz if math.isfinite(dz) else 0.0)
        self._arm_out = True
        self.event('weryfikacja', f'skan nadgarstkiem ŝ=({t.x:.2f}, {t.y:.2f})')

    def measure_scan(self, since: float):
        t = self.target
        self._still_sp, n = self._still_pose(t.x, t.y, since)
        self.event('skan', f'{n} detekcji z nieruchomej kamery nadgarstka')
        self._scan_q = self.q

    def moved_since_scan(self) -> bool:
        q0 = self._scan_q
        if q0 is None:
            return True
        turn = abs((self.q[2] - q0[2] + math.pi) % (2 * math.pi) - math.pi)
        return math.hypot(self.q[0] - q0[0], self.q[1] - q0[1]) > RESCAN_MOVE or \
            turn > RESCAN_TURN

    def start_rescan(self):
        r = self.pending_report
        hm = self.w.heightmap
        dz = float(hm.height_at(r.x, r.y) - hm.height_at(self.q[0], self.q[1]))
        self._carrying = False
        self.manip.scan(r.x, r.y, dz if math.isfinite(dz) else 0.0)
        self._arm_out = True

    def rescan_has_detections(self, since: float) -> bool:
        r = self.pending_report
        return self._still_pose(r.x, r.y, since)[0] is not None

    def measure_rescan(self, since: float) -> bool:
        r = self.pending_report
        sp, n = self._still_pose(r.x, r.y, since)
        self._scan_q = self.q
        if sp is None:
            recent = [p for t, p in self._wrist_poses if t >= since]
            near = min((math.hypot(p.position[0] - r.x, p.position[1] - r.y) for p in recent),
                       default=math.nan)
            seen = [w for w in self._wrist_seen if w[0] >= since]
            self.event('chwyt', f'ponowny skan: brak detekcji przy celu (klatek nadgarstka od '
                                f'{since:.1f} s: {len(seen)}, z detekcjami '
                                f'{sum(w[1] > 0 for w in seen)}, '
                                f'odrzuconych {sum(w[2] for w in seen)}'
                                f'; detekcji {len(recent)}, najbliższa {near:.2f} m, '
                                f'wszystkich w pamięci {len(self._wrist_poses)}) - cel '
                                'z poprzedniego pomiaru w ramce mapy')
            if r.sample_pose is not None and r.sample_pose.local_position is not None:
                r.sample_pose = replace(r.sample_pose, local_position=None, local_axis=None)
            return False
        shift = float(np.linalg.norm(sp.position[:2] - r.sample_pose.position[:2])) \
            if r.sample_pose is not None else float('nan')
        r.sample_pose = sp
        r.x, r.y, r.z = (float(v) for v in sp.position)
        self._close_poses = []
        self.event('chwyt', f'ponowny skan: {n} detekcji, cel przesunięty o '
                            f'{100 * shift:.1f} cm (mapa)')
        return True

    def report_certain(self) -> bool:
        t = self.target
        chk = check_report(self.belief, self.q, t.x, t.y, self.p.report, dz=self._dz(t.x, t.y))
        tau = threshold(self.n_reported, self.p.report)
        t.x, t.y = chk.x, chk.y
        self._in_reach = chk.in_reach
        sp = self._still_sp or self._sample_pose_near(chk.x, chk.y)
        if sp is not None:
            t.x, t.y = float(sp.position[0]), float(sp.position[1])
            self._in_reach = self.target_in_reach()
        self._report_decision = (chk.x, chk.y, chk.probability, tau)
        if chk.probability < tau:
            self.recovery = f'P_rep={chk.probability:.2f} < τ={tau:.2f}'
            return False
        if self.manip is not None and sp is None:
            self.recovery = (f'P_rep={chk.probability:.2f}, ale brak detekcji z nadgarstka '
                             f'przy ŝ')
            return False
        if not self._in_reach:
            r = math.hypot(t.x - self.q[0], t.y - self.q[1])
            b = math.degrees((math.atan2(t.y - self.q[1], t.x - self.q[0]) - self.q[2]
                              + math.pi) % (2 * math.pi) - math.pi)
            self.recovery = (f'ŝ poza zasięgiem ramienia: {r:.2f} m, {b:.0f}° '
                             f'(P_rep={chk.probability:.2f})')
        return True

    @property
    def in_reach(self) -> bool:
        return self._in_reach

    def enter_report(self):
        self.state = State.REPORT
        x, y, prob, tau = self._report_decision
        sp = self._still_sp or self._sample_pose_near(x, y)
        if sp is not None:
            x, y, z = (float(v) for v in sp.position)
        else:
            z = float(self.w.heightmap.height_at(x, y)) + self.p.camera.target_height
        self.pending_report = Report(self.n_reported + 1, x, y, z, prob, tau, self.q,
                                     self.now, sp, False)
        self.refine_shifted = False
        self._close_poses = []

    def _with_ground(self, sp: SamplePose) -> SamplePose:
        hm = self.w.heightmap
        z = float(hm.height_at(sp.position[0], sp.position[1]))
        dz = z - float(hm.height_at(self.q[0], self.q[1]))
        if not math.isfinite(z):
            return sp
        return replace(sp, ground_z=z, ground_dz=dz if math.isfinite(dz) else None)

    def start_pregrasp(self):
        self.manip.pregrasp(self._with_ground(self.pending_report.sample_pose))
        self._arm_out = True

    def refine_pose(self, since: float):
        r = self.pending_report
        old = r.sample_pose.position
        meas, n = self._still_pose(old[0], old[1], since)
        self.refine_shifted = False
        a = np.asarray(r.sample_pose.axis, float)
        if abs(float(a[2])) / max(float(np.linalg.norm(a)), 1e-9) > UPRIGHT_AXIS_Z:
            self.event('chwyt', f'próbka wbita: pomiar z bliska ({n} detekcji) pominięty - '
                                'cel ze skanu')
            return
        if meas is None:
            self.event('chwyt', 'pomiar z bliska: brak detekcji - chwyt z poprzedniej pozycji')
            return
        self._close_poses.append(meas)
        new = self._fuse(self._close_poses)
        prev = r.sample_pose
        if new.local_position is not None and prev.local_position is not None:
            shift = float(np.linalg.norm(new.local_position[:2] - prev.local_position[:2]))
        else:
            shift = float(np.linalg.norm(new.position[:2] - old[:2]))
        r.sample_pose = new
        r.x, r.y, r.z = (float(v) for v in new.position)
        dz = 100 * (new.position[2] - old[2])
        self.event('chwyt', f'pomiar z bliska #{len(self._close_poses)}: {n} detekcji, '
                            f'cel (mediana pomiarów) przesunięty o {100 * shift:.1f} cm, '
                            f'Δz {dz:+.1f} cm')
        self.refine_shifted = shift > REFINE_TOL

    @staticmethod
    def _fuse(poses: List[SamplePose]) -> SamplePose:
        med = np.median([p.position for p in poses], axis=0)
        best = min(poses, key=lambda p: float(np.linalg.norm(p.position - med)))
        local = None
        if all(p.local_position is not None for p in poses):
            local = np.median([p.local_position for p in poses], axis=0)
        return SamplePose(med, best.axis, local, best.local_axis)

    def start_grasp(self):
        self._carrying = True
        self.manip.grasp(self._with_ground(self.pending_report.sample_pose))

    def publish_report(self):
        r = self.pending_report
        r.stamp = self.now
        self.pending_report = None
        self.reporter.report(r)
        self.reports.append(r)
        self.n_reported += 1
        blob = match_candidate(find_candidates(self.belief, self.p.candidates), r.x, r.y,
                               TRACK_RADIUS)
        if blob is not None:
            self.belief.reset_to_prior(blob.cells, self._prior)
        self.belief.clear(r.x, r.y, self.p.report.clear_radius)
        self._drop_raw(r.x, r.y)
        self.event('zgłoszenie', f'#{r.index} ŝ=({r.x:.2f}, {r.y:.2f}) P_rep={r.probability:.2f}'
                   f' τ={r.threshold:.2f} przed chwytem={r.pregrasp_reached}'
                   f' chwycona={r.grasped}')
        self.target = None
        self.action = None
        self._stow()
        if self.n_reported >= self.p.belief.n_samples:
            self._finish(State.DONE, 'zgłoszono wszystkie próbki')
            return
        self.state = State.SEARCH
        self._replan = True

    def step(self, now: float, q: tuple):
        self.now = now
        self._odo += math.hypot(q[0] - self.q[0], q[1] - self.q[1]) if self.t0 is not None else 0.0
        self.q = q
        keep = max(STUCK_WINDOW, STALL_WINDOW)
        self._track = [p for p in self._track if now - p[0] <= keep] + [
            (now, q[0], q[1], self._odo)]
        if not self._backing and (not self._trail or math.dist(
                self._trail[-1], q[:2]) >= TRAIL_STEP):
            self._trail = self._trail[-(TRAIL_MAX - 1):] + [(q[0], q[1])]
        if self.t0 is None:
            self.t0 = now
            self.event('start', f'strategia {self.strategy.name}, '
                       f'masa beliefu {self.belief.mass():.2f}')
            if self.manip is not None:
                self._arm_out = True
                self._stow()
        self._update_views()
        self.tick()

    def status(self) -> dict:
        unseen, hidden, _ = self.belief.mass_split()
        return {'state': int(self.state), 'strategy': self.strategy.name,
                'reports': self.n_reported, 'elapsed': self.elapsed,
                'belief_mass': self.belief.mass(), 'belief_entropy': self.belief.entropy(),
                'belief_mass_unseen': unseen, 'belief_mass_hidden': hidden,
                'coverage': self.belief.coverage(),
                'detail': self.detail}
