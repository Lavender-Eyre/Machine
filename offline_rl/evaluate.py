"""Closed-loop evaluation of learned displacement policies, without rescue paths.

The policy receives only the current belief map and causal history summaries.
Frontier/A* are retained as an independent task-completion audit and a swept-
disk safety filter. Their planned displacements are NEVER executed here.
Ground truth is read only after an episode for retrospective coverage metrics.

The 0.1-cell goal tolerance is explicit: the demo's heuristic controller aligns
to 1e-5 cells, whereas this evaluator never snaps or aligns a learned action.
"""
from collections import deque
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

try:
    from .data import encode_observation
except ImportError:
    from offline_rl.data import encode_observation

from astar import AStar
from demo import goal_unreachable_reason
from frontier import FrontierDetector
from mapping import OccupancyGrid
from maze_env import Maze2D
from robot import Robot
from sensor import RaySensor
from stage import StageDetector
from state import get_state
from topology_graph import CellGraph


def _reachable_free_for_scoring(true_map, start):
    """Evaluator-only component; call after acting has finished."""
    free = np.asarray(true_map) == 0
    reached = np.zeros_like(free)
    x, y = np.rint(start).astype(int)
    if not free[y, x]:
        raise ValueError('Evaluation start is not free')
    queue = deque([(x, y)])
    reached[y, x] = True
    h, w = free.shape
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            if 0 <= nx < w and 0 <= ny < h and free[ny, nx] and not reached[ny, nx]:
                reached[ny, nx] = True
                queue.append((nx, ny))
    return reached


def evaluate_policy(agent, seeds, size=40, max_steps=300, *, policy_name=None,
                    trajectory_dir=None, audit_interval=20, no_progress_limit=12,
                    goal_tolerance=0.1, robot_radius=0.2, safety_margin=0.05,
                    stability_window=50, residual_cell_limit=6,
                    goal_min_distance=None, verbose=False):
    """Run ``agent.act(encoded_observation) -> [dx, dy]`` on held-out maps.

    Actions must already lie in the unit disk. Invalid outputs fail loudly;
    unsafe outputs are rejected, not replaced by a heuristic move. Return a
    JSON-serializable list containing successes AND failed/timeout episodes.
    ``trajectory_dir`` optionally saves attempted/accepted actions, belief
    maps, poses, stages and modes for an independently inspectable rollout.

    Mode changes use observations only. A full reachable-viewpoint audit can
    switch exploration to navigation; stage labels cannot. Audit paths are
    discarded. The goal/start coordinates are task metadata, not map access.
    """
    if int(size) < 20 or int(max_steps) < 1:
        raise ValueError('size >= 20 and max_steps >= 1 are required')
    if int(audit_interval) < 1 or int(no_progress_limit) < 1:
        raise ValueError('audit_interval and no_progress_limit must be positive')
    if not np.isfinite(goal_tolerance) or not 0 < goal_tolerance <= 0.1:
        raise ValueError('Require 0 < goal_tolerance <= 0.1 cells')
    output = Path(trajectory_dir) if trajectory_dir is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        seed = int(seed)
        np.random.seed(seed)
        reset = getattr(agent, 'reset', None)
        if callable(reset):
            reset()
        began = perf_counter()
        env = Maze2D(size=size, dynamic=False, dynamic_walls=False,
                     num_dynamic=0, goal_min_distance=goal_min_distance)
        robot = Robot(env.reset())
        start, goal = env.start.copy(), env.goal.copy()
        sensor = RaySensor(env, range=12, num_rays=32)
        mapping = OccupancyGrid(size)
        detector = FrontierDetector(policy='tour', residual_cell_limit=residual_cell_limit)
        astar = AStar(robot_radius=robot_radius, safety_margin=safety_margin)
        topology, stages = CellGraph(), StageDetector(window=stability_window)
        mapping.update(sensor.scan(robot.pos, detail=False), sensor.changed_cells)
        detector.record_motion(robot.pos)
        visits = np.zeros((size, size), dtype=np.uint32)
        sx, sy = np.rint(start).astype(int)
        visits[sy, sx] = 1
        previous_action = np.zeros(2, dtype=np.float32)
        mode, status = 'explore', 'step_limit'
        reason = None
        no_progress = no_information = 0
        audit_signature = None
        cached_signature = None
        audited_finished = False
        last_audit_step = -audit_interval
        audits = reopens = rejected = repeat_arrivals = accepted_moves = 0
        invalid_goal_reason = None
        distance = 0.0
        stage = 0
        last_new_cells = 0
        observations, centers, nodes = [], [], []
        poses, beliefs = [robot.pos.copy()], [mapping.grid.copy()]
        lengths = [0.0]
        stage_trace, mode_trace = [], []
        attempted_actions, accepted_actions, rejection_trace, rewards = [], [], [], []
        audit_events = []
        action_model_seconds = safety_seconds = task_audit_seconds = 0.0

        def observe_and_update_task(step, new_cells):
            nonlocal observations, centers, nodes, cached_signature, audit_signature
            nonlocal mode, audited_finished, last_audit_step, audits, reopens
            nonlocal invalid_goal_reason, reason, task_audit_seconds
            signature = mapping.grid.tobytes()
            if signature != cached_signature:
                observations = detector.detect(mapping.grid)
                nodes, _ = topology.build(mapping.grid)
                centers = [cluster.mean(axis=0) for cluster in observations]
                cached_signature = signature
            coverage = float(np.mean(mapping.grid != -1))
            # An observed wall/separation is the only immediate rejection of
            # a goal. An unknown cell by itself is never evidence of blockage.
            blockage = goal_unreachable_reason(goal, mapping.grid, robot.pos)
            if blockage is not None:
                invalid_goal_reason = blockage
                mode, reason = 'return', blockage
            due = (step-last_audit_step >= audit_interval or no_information >= 30)
            changed = audit_signature != signature
            # An unchanged map does not need the same expensive global audit.
            if mode != 'return' and due and changed:
                audit_began = perf_counter()
                previous_mode = mode
                view = detector.select_viewpoint(robot.pos, observations, mapping.grid,
                    sensor, astar, exhaustive=True,
                    allow_low_gain=(mode == 'goal_search'), goal=goal)
                # Small optional patches may be retired; a large doorway with
                # only a few currently visible cells must not be retired.
                if (view is None and detector.deferred_count > 0
                        and not detector.ignored_only and coverage < 0.94):
                    view = detector.select_viewpoint(robot.pos, observations, mapping.grid,
                        sensor, astar, exhaustive=True, allow_low_gain=True, goal=goal)
                audits += 1
                audited_finished = view is None
                if view is not None:
                    if mode == 'navigate':
                        reopens += 1
                    mode = 'explore' if mode != 'goal_search' else 'goal_search'
                else:
                    # Only a reachability test; not even the first A* action
                    # is sent to the robot or the learned policy observation.
                    safe_goal_path = astar.search(robot.pos, goal, mapping.grid)
                    if len(safe_goal_path):
                        mode = 'navigate'
                    else:
                        mode = 'goal_search'
                        recovery = detector.select_viewpoint(robot.pos, observations,
                            mapping.grid, sensor, astar, exhaustive=True,
                            allow_low_gain=True, goal=goal)
                        if recovery is None:
                            mode, reason = 'return', 'no_safe_goal_route_after_observation_audit'
                audit_signature, last_audit_step = signature, step
                audit_events.append(dict(step=int(step), mode_before=previous_mode,
                    mode_after=mode, useful_viewpoint_exists=view is not None,
                    known_grid_coverage=coverage, max_gain=float(detector.max_gain)))
                task_audit_seconds += perf_counter()-audit_began
            gain = detector.max_gain if audit_signature == signature else None
            return stages.update(robot.pos, nodes, coverage, goal, timestep=step,
                new_cells=new_cells, frontier_count=len(observations),
                best_information_gain=gain, topology_snapshot=topology.snapshot,
                exploration_finished=audited_finished and audit_signature == signature,
                navigating=mode in ('navigate', 'return'))

        stage = observe_and_update_task(0, 0)
        stage_trace.append(stage)
        mode_trace.append(mode)
        for step in range(max_steps):
            state = get_state(robot, mapping.grid, stage, centers, nodes)
            encoded = encode_observation(state, size, goal, start, mode,
                                         previous_action, visits)
            model_began = perf_counter()
            attempted = np.asarray(agent.act(encoded), dtype=np.float32)
            action_model_seconds += perf_counter()-model_began
            if (attempted.shape != (2,) or not np.all(np.isfinite(attempted))
                    or np.linalg.norm(attempted.astype(float)) > 1.0001):
                raise ValueError(f'Policy must output a finite unit-disk action; got {attempted!r}')
            old_pos = robot.pos.copy()
            known_before = int(np.count_nonzero(mapping.grid != -1))
            destination = (old_pos+attempted).astype(np.float32)
            check_began = perf_counter()
            unsafe = not astar.motion_is_free(old_pos, destination, mapping.grid)
            safety_seconds += perf_counter()-check_began
            if unsafe:
                rejected += 1
            else:
                robot.pos = destination
            action = robot.pos-old_pos
            moved = float(np.linalg.norm(action.astype(np.float64)))
            distance += moved
            if moved > 1e-6:
                x, y = np.rint(robot.pos).astype(int)
                repeat_arrivals += int(visits[y, x] > 0)
                visits[y, x] += 1
                accepted_moves += 1
                detector.record_motion(robot.pos)
            previous_action = action.copy()
            mapping.update(sensor.scan(robot.pos, detail=False), sensor.changed_cells)
            detector.set_dynamic_changes(mapping.changed_cells)
            last_new_cells = int(np.count_nonzero(mapping.grid != -1))-known_before
            no_information = no_information+1 if last_new_cells == 0 else 0
            no_progress = no_progress+1 if moved < 1e-6 and last_new_cells == 0 else 0
            stage = observe_and_update_task(step+1, last_new_cells)
            reward = float(last_new_cells-0.05*moved-int(unsafe))
            if mode == 'navigate' and np.linalg.norm(robot.pos-goal) <= goal_tolerance:
                status, reason = 'goal_reached', 'learned_action_reached_goal_tolerance'
                reward += 10.0
            elif mode == 'return' and np.linalg.norm(robot.pos-start) <= goal_tolerance:
                status = 'returned_to_start'
                reward -= 10.0
            elif no_progress >= no_progress_limit:
                status, reason = 'no_progress', f'no_motion_or_information_for_{no_progress_limit}_steps'
                reward -= 10.0
            poses.append(robot.pos.copy())
            beliefs.append(mapping.grid.copy())
            lengths.append(distance)
            stage_trace.append(stage)
            mode_trace.append(mode)
            attempted_actions.append(attempted.copy())
            accepted_actions.append(action.copy())
            rejection_trace.append(unsafe)
            rewards.append(reward)
            if verbose and (step % 50 == 0 or status != 'step_limit'):
                print(f'policy={policy_name or type(agent).__name__} seed={seed} step={step+1} '
                      f'mode={mode} pos={robot.pos} known={np.mean(mapping.grid != -1):.3f} '
                      f'goal_distance={np.linalg.norm(robot.pos-goal):.3f} status={status}', flush=True)
            if status != 'step_limit':
                break

        # Truth is strictly downstream of the action loop. These metrics do
        # not control policy features, rewards, stopping or mode transitions.
        reachable = _reachable_free_for_scoring(env.map, start)
        belief_frames = np.stack(beliefs)
        free_curve = np.mean(belief_frames[:, reachable] != -1, axis=1)
        achieved90 = np.flatnonzero(free_curve >= 0.9)
        final_free_coverage = float(free_curve[-1])
        success = status == 'goal_reached'
        row = dict(seed=seed, size=int(size), policy=policy_name or type(agent).__name__,
            status=status, completion_reason=reason or 'max_steps_reached',
            goal_reached=success, task_success_95=bool(success and final_free_coverage >= 0.95),
            returned_to_start=status == 'returned_to_start', return_reason=reason if mode == 'return' else None,
            goal_invalid_reason=invalid_goal_reason, steps=len(rewards),
            path_length=distance, path_to_90_free_coverage=float(lengths[int(achieved90[0])]) if len(achieved90) else None,
            reachable_free_coverage=final_free_coverage,
            known_grid_coverage=float(np.mean(mapping.grid != -1)),
            missing_reachable_free=int(np.count_nonzero(reachable & (mapping.grid == -1))),
            goal_distance=float(np.linalg.norm(robot.pos-goal)), raw_return=float(sum(rewards)),
            motion_rejections=rejected, motion_rejection_rate=rejected/max(1, len(rewards)),
            repeat_arrivals=repeat_arrivals, accepted_moves=accepted_moves,
            visited_repeat_fraction=repeat_arrivals/max(1, accepted_moves),
            final_stage=int(stage), final_mode=mode, stage_events=stages.transitions,
            completion_audits=audits, exploration_reopens=reopens,
            seconds=perf_counter()-began, action_model_seconds=action_model_seconds,
            safety_seconds=safety_seconds, task_audit_seconds=task_audit_seconds,
            start=start.tolist(), goal=goal.tolist(), final_position=robot.pos.tolist(),
            goal_tolerance=float(goal_tolerance), heuristic_motion_fallback=False,
            protocol=dict(sensor_range=12, sensor_rays=32, detail_scan=False,
                robot_radius=robot_radius, safety_margin=safety_margin,
                max_steps=int(max_steps), audit_interval=int(audit_interval),
                stage_window=int(stability_window), no_progress_limit=int(no_progress_limit),
                visit_counting='start plus accepted nonzero-motion endpoints',
                truth_access='post-episode coverage evaluation only',
                goal_alignment='no snapping; <=0.1 cell vs demo exact 1e-5 alignment',
                action_control='learned dx,dy only; unsafe proposals rejected; no A* motion fallback'))
        if output is not None:
            safe_name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(row['policy']))
            path = output/f'{safe_name}_{size}_{seed}.trajectory.npz'
            np.savez_compressed(path, positions=np.asarray(poses), belief_grids=belief_frames,
                attempted_actions=np.asarray(attempted_actions), actions=np.asarray(accepted_actions),
                motion_rejected=np.asarray(rejection_trace, dtype=bool),
                rewards=np.asarray(rewards, dtype=np.float32), stages=np.asarray(stage_trace),
                modes=np.asarray(mode_trace), path_lengths=np.asarray(lengths),
                reachable_free_coverage=free_curve, start=start, goal=goal,
                visit_counts=visits, audit_events_json=json.dumps(audit_events),
                metrics_json=json.dumps(row, ensure_ascii=False))
            row['trajectory_path'] = str(path.resolve())
        rows.append(row)
    return rows


class _ZeroPolicy:
    def act(self, observation):
        return np.zeros(2, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2001])
    parser.add_argument('--size', type=int, default=40)
    parser.add_argument('--max-steps', type=int, default=20)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trajectory-dir', type=Path)
    parser.add_argument('--self-test', action='store_true',
                        help='Check no heuristic fallback with a stationary policy; this is not RL performance')
    args = parser.parse_args()
    if not args.self_test:
        parser.error('Load a trained agent in the training driver and call evaluate_policy; CLI is --self-test only')
    rows = evaluate_policy(_ZeroPolicy(), args.seeds, args.size, args.max_steps,
        policy_name='zero_action_safety_test', trajectory_dir=args.trajectory_dir)
    for row in rows:
        assert row['path_length'] == 0.0, 'A stationary policy must never acquire heuristic movement'
        assert row['final_position'] == row['start']
        assert not row['goal_reached']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(kind='no_fallback_smoke_test', rows=rows),
                                    indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'self_test': 'passed', 'episodes': len(rows), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
