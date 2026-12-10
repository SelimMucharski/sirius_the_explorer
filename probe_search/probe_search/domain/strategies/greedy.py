from typing import Optional

import numpy as np
from probe_search.domain.strategies.base import Action, APPROACH, PlanningContext, Strategy
from scipy.sparse import csr_matrix

DEFER_VIEWS = 4
DEFER_SPACING = 1.0


class Greedy(Strategy):
    name = 'greedy'

    def __init__(self, params):
        super().__init__(params)
        self._to_cache = {}

    def _defers(self) -> bool:
        return self.params.planner.defer_cost

    def _observe_scores(self, ctx: PlanningContext):
        vs = ctx.views
        p = ctx.belief.p.copy()
        for c in ctx.candidates:
            p[c.cells] = 0.0
        novel = ctx.belief.view_novelty(vs)
        V = csr_matrix((vs.V.data * novel, vs.indices, vs.indptr), shape=vs.V.shape)
        RV = csr_matrix((vs.RV.data * novel, vs.indices, vs.indptr), shape=vs.V.shape)
        exp_det = V @ p
        rng = RV @ p
        r_hat = rng / np.maximum(exp_det, 1e-12)
        cp, tp = self.params.candidates, self.params.travel
        t_follow = (np.maximum(r_hat - cp.approach_distance, 0.0) / tp.v_max
                    + tp.t_overhead + cp.t_verify)
        T = ctx.view_times()
        return exp_det / (T + exp_det * t_follow), exp_det, T, V, p, t_follow

    def _approach_score(self, ctx: PlanningContext, cand) -> tuple:
        k, T = ctx.approach_time(cand)
        return cand.mass / (T + self.params.candidates.t_verify), T

    def _drive_to(self, ctx: PlanningContext, x: float, y: float) -> np.ndarray:
        tr = ctx.travel
        key = (tr.version, tr.nearest_traversable(x, y))
        d = self._to_cache.get(key)
        if d is None:
            if len(self._to_cache) > 64:
                self._to_cache.clear()
            d = self._to_cache[key] = tr.drive_times_to(x, y)
        return d

    def _deferral(self, ctx: PlanningContext, S, gain, T, rho: float) -> list:
        if not self._defers() or not np.isfinite(rho) or rho <= 0:
            return []
        near = np.flatnonzero(np.isfinite(S) & (T <= self.params.planner.defer_near_time)
                              & (gain > 0))
        vs = ctx.views
        here_cell = ctx.travel.nearest_traversable(ctx.q[0], ctx.q[1])
        out, picked = [], []
        for u in near[np.argsort(-S[near])]:
            u = int(u)
            if any(np.hypot(vs.xs[u] - vs.xs[k], vs.ys[u] - vs.ys[k]) < DEFER_SPACING
                   for k in picked):
                continue
            picked.append(u)
            to_u = self._drive_to(ctx, float(vs.xs[u]), float(vs.ys[u]))

            def loss(cells, overlap, to_u=to_u, here=float(to_u[here_cell]),
                     g_u=float(gain[u])):
                dt = np.maximum(np.nan_to_num(to_u[cells] - here, nan=np.inf), 0.0)
                return np.minimum(np.maximum(g_u - overlap, 0.0), rho * dt)
            out.append((u, loss))
            if len(out) >= DEFER_VIEWS:
                break
        return out

    def _scored(self, ctx: PlanningContext):
        S, gain, T, V, p, t_follow = self._observe_scores(ctx)
        app = []
        for c in ctx.candidates:
            s, Ta = self._approach_score(ctx, c)
            app.append([c, s, Ta])
        finite = [x for x in list(S[np.isfinite(S)]) + [a[1] for a in app] if np.isfinite(x)]
        rho = max(finite) if finite else np.nan
        info = ''
        defer = self._deferral(ctx, S, gain, T, rho)
        if defer:
            vs = ctx.views
            L = np.zeros(len(S))
            app_cells = []
            for c, s, _ in app:
                k, _ = ctx.approach_time(c)
                app_cells.append(int(c.app_cell[k]) if k >= 0 and np.isfinite(s) else -1)
            La = np.zeros(len(app))
            for u, loss in defer:
                row = V.getrow(u)
                w = np.zeros(V.shape[1])
                w[row.indices] = row.data * p[row.indices]
                L = np.maximum(L, loss(vs.cells, V @ w))
                for j, cell in enumerate(app_cells):
                    if cell >= 0:
                        La[j] = max(La[j], float(loss(np.array([cell]), np.zeros(1))[0]))
            S = np.where(np.isfinite(S), (gain - L) / (T + gain * t_follow), S)
            for j, a in enumerate(app):
                if app_cells[j] >= 0:
                    a[1] = (a[0].mass - La[j]) / (a[2] + self.params.candidates.t_verify)
            info = f' (odłożenie: u={[u for u, _ in defer]}, ρ={rho:.2e}/s)'
        return S, gain, T, app, info

    def choose(self, ctx: PlanningContext) -> Optional[Action]:
        S, gain, T, app, info = self._scored(ctx)
        best = None
        if np.isfinite(S).any():
            v = int(np.argmax(np.where(np.isfinite(S), S, -np.inf)))
            if gain[v] >= self.params.planner.min_gain and S[v] > 0 and np.isfinite(T[v]):
                best = ctx.observe_action(
                    v, float(S[v]), T[v],
                    f'obserwacja zysk={gain[v]:.3f} T={T[v]:.1f}s S={S[v]:.2e}/s{info}')
        for c, s, _ in app:
            if np.isfinite(s) and (best is None or s > best.value):
                a = ctx.approach_action(c, float(s))
                if a is not None:
                    a.detail += f' S={s:.2e}/s'
                    best = a
        return best

    def value_of(self, ctx: PlanningContext, action: Action) -> float:
        S, _, _, app, _ = self._scored(ctx)
        if action.kind == APPROACH:
            if action.candidate is None:
                return 0.0
            for c, s, _ in app:
                if c is action.candidate:
                    return float(s) if np.isfinite(s) else 0.0
            s, _ = self._approach_score(ctx, action.candidate)
            return float(s) if np.isfinite(s) else 0.0
        s = S[action.view]
        return float(s) if np.isfinite(s) else 0.0
