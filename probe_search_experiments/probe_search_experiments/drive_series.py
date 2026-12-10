import argparse
import json
import os
import signal
import subprocess
import time

from ament_index_python.packages import get_package_share_directory
from probe_search_experiments.run_series import cleanup
import yaml


def run(world, name, start, goals, a):
    yard, level = world.split(':')
    tag = f'{yard}_{level}_{name}'
    known = os.path.join(get_package_share_directory('probe_search'), 'config', 'maps',
                         f'{yard}_{level}_known_traversability.yaml')
    flat = [c for g in goals for c in g[1][:2]]
    cmd = ['ros2', 'launch', 'probe_search_experiments', 'drive_test.launch.py',
           f'yard:={yard}', f'level:={level}', f'x:={start[0]}', f'y:={start[1]}',
           f'z:={start[2] + 0.08}', f'yaw:={start[3]}', f'goals:={flat}',
           f'labels:={[g[0] for g in goals]}', f'goal_timeout:={a.goal_timeout}',
           f'output:={os.path.join(a.out, "results.jsonl")}', f'run:={tag}',
           f'known_obstacles:={"true" if a.known and os.path.exists(known) else "false"}',
           f'photo_dir:={os.path.join(a.out, "photos")}',
           f'camera_obstacles:={"false" if a.geometric else "true"}',
           f'centered_paths:={"false" if a.mission_params else "true"}']
    if a.nav2_set:
        cmd.append(f'nav2_set:={";".join(a.nav2_set)}')
    t0 = time.monotonic()
    with open(os.path.join(a.out, f'{tag}.log'), 'w') as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(a.wall_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if not a.keep_others:
        cleanup(os.getpgid(0))
    print(f'{tag}: {time.monotonic() - t0:.0f} s', flush=True)


def done_runs(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line).get('run') for line in f if line.strip()}


def summary(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    by = {}
    for r in rows:
        if 'goal' not in r:
            continue
        w = r['run'].rsplit('_', 1)[0]
        by.setdefault(w, []).append(r)
    for w, rs in sorted(by.items()):
        ok = sum(r['reached'] for r in rs)
        print(f'{w}: {ok}/{len(rs)} celów osiągniętych; ' + ', '.join(
            f"{r['run'].rsplit('_', 1)[1]}->{r['goal']} {'OK' if r['reached'] else r['status']}"
            f" ({r['final_dist']:.1f} m, {r['sim_time']:.0f} s)" for r in rs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--worlds', nargs='+', default=['erc2025:dense', 'erc2026:dense'],
                    help='<yard>:<base|medium|dense>[@start,start,...]')
    ap.add_argument('--starts', nargs='*', default=None, help='domyślnie wszystkie test_starts')
    ap.add_argument('--legs', type=int, default=2)
    ap.add_argument('--keep-others', action='store_true',
                    help='sprzątaj tylko własne procesy (nie zabijaj innych gz sim, np. '
                         'generatora zbiorów)')
    ap.add_argument('--geometric', action='store_true',
                    help='bez przeszkód z kamery - Nav2 zna tylko mapę (z --known: test geometrii '
                         'i fizyki świata, nie percepcji)')
    ap.add_argument('--known', action='store_true',
                    help='medium/dense: planer zna przeszkody świata '
                         '(mapa <yard>_<level>_known_traversability)')
    ap.add_argument('--mission-params', action='store_true',
                    help='parametry Nav2 misji (bez łagodniejszej inflacji globalnej testu)')
    ap.add_argument('--nav2-set', nargs='*', default=[],
                    help="nadpisania nav2_params 'węzeł.ros__parameters.a.b=wartość' (strojenie)")
    ap.add_argument('--goal-timeout', type=float, default=240.0, help='[s] czasu symulacji')
    ap.add_argument('--wall-timeout', type=float, default=1800.0, help='[s] na przebieg')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    cfg = os.path.join(get_package_share_directory('sirius_gazebo'), 'config')
    done = done_runs(os.path.join(a.out, 'results.jsonl'))
    if not a.keep_others:
        cleanup(os.getpgid(0))
    for spec in a.worlds:
        world, _, only = spec.partition('@')
        only = only.split(',') if only else a.starts
        pts = yaml.safe_load(open(os.path.join(cfg, f'{world.split(":")[0]}_points.yaml')))
        starts = list(pts['test_starts'].items())
        for k, (name, s) in enumerate(starts):
            if only and name not in only:
                continue
            if f'{world.replace(":", "_")}_{name}' in done:
                continue
            goals = [starts[(k + i) % len(starts)] for i in range(1, a.legs + 1)]
            run(world, name, s, goals, a)
    summary(os.path.join(a.out, 'results.jsonl'))


if __name__ == '__main__':
    main()
