from dataclasses import dataclass, field, fields, is_dataclass, replace
import math
from typing import List


@dataclass(frozen=True)
class CameraParams:
    hfov_deg: float = 96.8
    vfov_deg: float = 64.7
    r_min: float = 0.3
    r_max: float = 6.0
    mount_x: float = 0.223
    mount_z: float = 0.392
    mount_pitch_deg: float = 0.0
    frame_margin_deg: float = 5.0
    target_height: float = 0.03
    occlusion_margin: float = 0.02
    occlusion_step: float = 0.1
    occlusion_skip_end: float = 0.25


@dataclass(frozen=True)
class DetectorParams:
    pd_max: float = 0.85
    r_full: float = 2.5
    edge_falloff: float = 0.3
    sigma0: float = 0.05
    sigma1: float = 0.04
    lambda_fa: float = 0.0035
    calibration_file: str = ''


@dataclass(frozen=True)
class BeliefParams:
    cell_size: float = 0.2
    n_samples: int = 3
    ell_min: float = -10.0
    ell_max: float = 12.0
    gate_dir_buckets: int = 8
    gate_range_ratio: float = 1.5
    gate_range_min: float = 0.3
    prior_max_slope_deg: float = 35.0
    detection_window_sigmas: float = 3.0
    explain_away: bool = True


@dataclass(frozen=True)
class TravelParams:
    v_max: float = 0.6
    w_max: float = 0.8
    t_overhead: float = 2.0
    slope_max_deg: float = 20.0
    uphill_cost: float = 2.0
    downhill_cost: float = 0.5
    robot_radius: float = 0.55
    roughness_max: float = 0.12
    edge_margin: float = 1.5
    bump_max: float = 0.15


@dataclass(frozen=True)
class ViewParams:
    vp_step: float = 1.0
    n_yaw: int = 8
    edge_clearance: float = 0.0


@dataclass(frozen=True)
class CandidateParams:
    p_seed: float = 0.02
    approach_distance: float = 0.78
    front_verify_distance: float = 1.15
    n_approach_dirs: int = 8
    t_verify: float = 15.0
    p_abandon: float = 0.05
    p_approach_min: float = 0.1
    block_time: float = 90.0
    max_mass_under_rover: float = 0.1


@dataclass(frozen=True)
class ReportParams:
    thresholds: List[float] = field(default_factory=lambda: [0.78, 0.78, 0.78])
    epsilon: float = 0.15
    clear_radius: float = 0.4
    workspace_root_x: float = 0.1145
    workspace_r_min: float = 0.63
    workspace_dz: List[float] = field(
        default_factory=lambda: [-0.06, -0.03, 0.0, 0.015, 0.03, 0.06])
    workspace_r_max_dz: List[float] = field(
        default_factory=lambda: [0.62, 0.68, 0.72, 0.74, 0.76, 0.78])
    workspace_half_angle_deg: float = 75.0
    reach_margin: float = 0.035
    reach_angle_margin_deg: float = 10.0
    max_verify_attempts: int = 2


@dataclass(frozen=True)
class PlannerParams:
    strategy: str = 'greedy'
    hysteresis: float = 0.25
    replan_period: float = 3.0
    min_gain: float = 1e-4
    horizon_depth: int = 3
    beam_width: int = 10
    beam_candidates: int = 20
    approach_threshold: float = 0.5
    meander_overlap: float = 0.2
    meander_waypoint_step: float = 2.0
    waypoint_reached: float = 1.0
    frontier_min_gain: float = 6.0
    defer_cost: bool = True
    defer_near_time: float = 20.0
    coverage_passes: int = 0


@dataclass(frozen=True)
class WristParams:
    scan_height: float = 0.5
    scan_timeout: float = 25.0
    pregrasp_timeout: float = 25.0
    pregrasp_ik_timeout: float = 90.0
    pregrasp_height: float = 0.05
    grasp_depth: float = 0.012
    grasp: bool = True
    grasp_timeout: float = 40.0
    match_radius: float = 0.3


@dataclass(frozen=True)
class MissionParams:
    t_max: float = 1800.0
    score_steps: List[float] = field(
        default_factory=lambda: [450.0, 750.0, 1050.0, 1350.0])
    score_factors: List[float] = field(
        default_factory=lambda: [1.0, 0.9, 0.8, 0.7, 0.6])
    use_wrist: bool = True

    def score_factor(self, t: float) -> float:
        for step, f in zip(self.score_steps, self.score_factors):
            if t <= step:
                return f
        return self.score_factors[len(self.score_steps)]


@dataclass(frozen=True)
class OcclusionParams:
    depth: bool = True
    obstacles: bool = True
    target_height: float = 0.08
    lying_height: float = 0.03
    lying_fraction: float = 0.5
    depth_margin: float = 0.05
    sample_extent: float = 0.05
    min_rise: float = 0.05
    update_period: float = 5.0


@dataclass(frozen=True)
class SearchParams:
    camera: CameraParams = field(default_factory=CameraParams)
    detector: DetectorParams = field(default_factory=DetectorParams)
    belief: BeliefParams = field(default_factory=BeliefParams)
    travel: TravelParams = field(default_factory=TravelParams)
    views: ViewParams = field(default_factory=ViewParams)
    candidates: CandidateParams = field(default_factory=CandidateParams)
    report: ReportParams = field(default_factory=ReportParams)
    planner: PlannerParams = field(default_factory=PlannerParams)
    mission: MissionParams = field(default_factory=MissionParams)
    wrist: WristParams = field(default_factory=WristParams)
    occlusion: OcclusionParams = field(default_factory=OcclusionParams)
    wrist_camera: CameraParams = field(default_factory=lambda: CameraParams(
        hfov_deg=70.5, vfov_deg=47.7, r_min=0.1, r_max=1.2, mount_x=0.0, mount_z=0.0,
        frame_margin_deg=0.0,
        occlusion_step=0.03, occlusion_skip_end=0.05))
    wrist_detector: DetectorParams = field(default_factory=lambda: DetectorParams(
        pd_max=0.95, r_full=0.7, edge_falloff=0.2, sigma0=0.01, sigma1=0.02, lambda_fa=0.08))

    @property
    def hfov(self) -> float:
        return math.radians(self.camera.hfov_deg)

    @property
    def vfov(self) -> float:
        return math.radians(self.camera.vfov_deg)

    @property
    def wrist_hfov(self) -> float:
        return math.radians(self.wrist_camera.hfov_deg)

    @property
    def wrist_vfov(self) -> float:
        return math.radians(self.wrist_camera.vfov_deg)


def _merge(base, data):
    if not data:
        return base
    known = {f.name for f in fields(base)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'{type(base).__name__}: nieznane parametry {sorted(unknown)}')
    kwargs = {}
    for name, value in data.items():
        default = getattr(base, name)
        if is_dataclass(default):
            kwargs[name] = _merge(default, value)
        elif isinstance(default, list):
            kwargs[name] = [type(default[0])(v) for v in value] if default else list(value)
        elif isinstance(default, bool):
            kwargs[name] = value if isinstance(value, bool) else str(value).lower() == 'true'
        else:
            kwargs[name] = type(default)(value)
    return replace(base, **kwargs)


def from_dict(data: dict) -> SearchParams:
    return _merge(SearchParams(), data or {})


def flatten(params: SearchParams) -> dict:
    out = {}
    for section in fields(params):
        sub = getattr(params, section.name)
        for f in fields(sub):
            out[f'{section.name}.{f.name}'] = getattr(sub, f.name)
    return out


def from_flat(flat: dict) -> SearchParams:
    nested = {}
    for key, value in flat.items():
        section, name = key.split('.', 1)
        nested.setdefault(section, {})[name] = value
    return from_dict(nested)


def with_section(params: SearchParams, section: str, **changes) -> SearchParams:
    return replace(params, **{section: replace(getattr(params, section), **changes)})
