"""Unknown-map exploration with a 3D viewer; choose a goal on a blank map."""
import argparse
from collections import deque
from pathlib import Path
from time import perf_counter
from secrets import randbits
import numpy as np
from maze_env import Maze2D
from robot import Robot
from sensor import RaySensor
from mapping import OccupancyGrid
from frontier import FrontierDetector
from astar import AStar
from topology_graph import CellGraph
from stage import StageDetector
from dataset import OfflineDataset
from state import get_state
from runtime_metrics import RuntimeMetrics


def select_goal(env):
    """Pick an unverified goal on blank axes, without reading the true map."""
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import MouseButton

    height = width = env.size
    sx, sy = np.rint(env.start).astype(int)

    fig, ax = plt.subplots(figsize=(9, 9))
    fig.canvas.manager.set_window_title('Select goal - Maze2D')
    ax.set_facecolor('white')
    ax.set_aspect('equal')
    ax.scatter(*env.start, c='blue', s=90, label='Start', zorder=3)
    ax.legend(loc='upper right')
    ax.set(xlabel='x', ylabel='y', xlim=(-0.5, width-0.5),
           ylim=(-0.5, height-0.5), title='Click to set a goal in the unknown map')
    message = fig.text(0.5, 0.025, 'Map hidden; goal checked during exploration. Blue: start | Esc / close: cancel',
                       ha='center', fontsize=10)
    selected = False

    def reject(reason):
        message.set_text(reason)
        message.set_color('red')
        fig.canvas.draw_idle()

    def on_click(event):
        nonlocal selected
        toolbar = getattr(fig.canvas, 'toolbar', None)
        if (selected or event.inaxes is not ax or event.button != MouseButton.LEFT
                or (toolbar is not None and toolbar.mode)):
            return
        if event.xdata is None or event.ydata is None:
            return
        if not np.all(np.isfinite([event.xdata, event.ydata])):
            return
        if not (-0.5 <= event.xdata < width-0.5 and -0.5 <= event.ydata < height-0.5):
            return
        x, y = np.rint([event.xdata, event.ydata]).astype(int)
        if (x, y) == (sx, sy):
            reject('This is the start. Please choose a different goal.')
        else:
            env.goal = np.array([x, y], dtype=float)
            # No ground-truth validation or distance calculation at setup.
            env.goal_path_distance = None
            selected = True
            print(f'Manual goal selected: {env.goal}')
            plt.close(fig)

    def on_key(event):
        if event.key == 'escape':
            plt.close(fig)

    callbacks = [fig.canvas.mpl_connect('button_press_event', on_click),
                 fig.canvas.mpl_connect('key_press_event', on_key)]
    print('Left-click the blank map to select an unverified goal; close to cancel.')
    try:
        plt.show(block=True)
    finally:
        for callback in callbacks:
            fig.canvas.mpl_disconnect(callback)
        plt.close(fig)
    return selected


def goal_unreachable_reason(goal, grid, robot_pos=None):
    """Prove blockage using observations only; unknown is not an obstacle.

    Connectivity is an optimistic *test*, not a motion plan: if a goal cannot
    be connected even through unknown cells, observed walls separate it.
    Actual navigation and return paths still use A* on grid == 0 only.
    """
    h, w = grid.shape
    gx, gy = np.rint(goal).astype(int)
    if not (0 <= gx < w and 0 <= gy < h):
        return 'goal_out_of_bounds'
    if grid[gy, gx] == 1:
        return 'goal_observed_as_obstacle'
    if robot_pos is None:
        return None
    sx, sy = np.rint(robot_pos).astype(int)
    possible = (grid == 0) | (grid == -1)
    queue = deque([(sx, sy)])
    possible[sy, sx] = False
    while queue:
        x, y = queue.popleft()
        if (x, y) == (gx, gy):
            return None
        for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            if 0 <= nx < w and 0 <= ny < h and possible[ny, nx]:
                possible[ny, nx] = False
                queue.append((nx, ny))
    return 'goal_separated_by_observed_obstacles'


def run(size=80, max_steps=3000, render=True, seed=None,
        coverage_threshold=0.95, low_gain=8, stability_window=50,
        output='viewpoint_dataset.pkl', goal_min_distance=None, render_every=8,
        manual_goal=None, coverage_slack=0.01, benchmark=True,
        benchmark_seconds=3.0, exploration_policy='tour', complete_coverage=None,
        residual_cell_limit=6, return_on_invalid_goal=False, view='2d',
        wall_height=2.5, motion_speed=32.0, render_fps=60,
        replay_output=None, inspector=True, wall_material='stone', detail_scan=True,
        robot_radius=0.2, safety_margin=0.05, history_window=200,
        policy_weights=(1.0, 0.35, 0.2, 0.25),
        normalization_scales=(64.0, 40.0, 1.0, 1.0), decision_policy=None):
    if not 0 <= coverage_slack <= coverage_threshold <= 1:
        raise ValueError('Require 0 <= coverage_slack <= coverage_threshold <= 1')
    if not np.isfinite(benchmark_seconds) or benchmark_seconds < 0:
        raise ValueError('benchmark_seconds must be finite and nonnegative')
    if complete_coverage is None:
        complete_coverage = False
    if residual_cell_limit < 0:
        raise ValueError('residual_cell_limit must be nonnegative')
    if view not in ('2d', '3d'):
        raise ValueError("view must be '2d' or '3d'")
    if not np.isfinite(wall_height) or wall_height <= 0:
        raise ValueError('wall_height must be finite and positive')
    if not np.isfinite(motion_speed) or motion_speed <= 0:
        raise ValueError('motion_speed must be finite and positive')
    if not np.isfinite(render_fps) or not 1 <= render_fps <= 240:
        raise ValueError('render_fps must be finite and between 1 and 240')
    if wall_material not in ('stone', 'metal'):
        raise ValueError("wall_material must be 'stone' or 'metal'")
    if stability_window < 2 or max_steps < 1:
        raise ValueError('stability_window >= 2 and max_steps >= 1 are required')
    # The learned high-level selector replaces candidate ranking only. Common
    # candidate generation, completion audits, A* and physical safety stay in
    # this controller. No neural policy directly commands robot displacement.
    if decision_policy is not None:
        exploration_policy = 'balanced'
    behavior_policy = (exploration_policy if decision_policy is None else
                       getattr(decision_policy, 'name', type(decision_policy).__name__))
    model_metadata = ({} if decision_policy is None else
                      dict(getattr(decision_policy, 'model_metadata', {})))
    seed = randbits(32) if seed is None else int(seed)
    np.random.seed(seed)
    profiler = RuntimeMetrics()
    env = Maze2D(size=size, dynamic=False, dynamic_walls=False, num_dynamic=0,
                 goal_min_distance=goal_min_distance)
    # Interactive runs wait for the user's choice before any sensing or motion.
    # Headless experiments retain the reproducible automatically sampled goal.
    if manual_goal is None:
        manual_goal = render
    if manual_goal and not select_goal(env):
        print('Goal selection cancelled. Simulation not started; dataset not saved.')
        dataset = OfflineDataset()
        dataset.metrics = dict(selections=0, replans=0, seconds=0.0, goal_distance=None,
                               total_path_length=0.0,
                               completion_reason='goal_selection_cancelled',
                               coverage_at_goal_switch=None, remaining_gain_at_goal_switch=None)
        return 'cancelled', 0.0, dataset
    robot, sensor = Robot(env.reset()), RaySensor(env, range=12, num_rays=32)
    if render:
        env.path_history.append(robot.pos.copy())
    mapping = OccupancyGrid(env.size)
    detector = FrontierDetector(policy=exploration_policy, residual_cell_limit=residual_cell_limit,
                                history_window=history_window, policy_weights=policy_weights,
                                normalization_scales=normalization_scales)
    detector.decision_policy = decision_policy
    astar = AStar(robot_radius=robot_radius, safety_margin=safety_margin)
    topology, stages = CellGraph(), StageDetector(window=stability_window)
    dataset = OfflineDataset(map_seed=seed, behavior_policy=behavior_policy,
        config=dict(size=size, max_steps=max_steps, sensor_range=sensor.range,
                    sensor_rays=sensor.num_rays, detail_scan=bool(detail_scan),
                    robot_radius=robot_radius, safety_margin=safety_margin,
                    stability_window=stability_window, history_window=history_window,
                    policy_weights=list(policy_weights), normalization_scales=list(normalization_scales),
                    coverage_threshold=coverage_threshold, complete_coverage=bool(complete_coverage),
                    residual_cell_limit=residual_cell_limit,
                    reward=dict(new_known_cell=1., distance=-.05, goal=10.,
                                rejected_motion=-1., task_failure=-10.),
                    start=env.start.tolist(), goal=env.goal.tolist(),
                    highlevel_policy=behavior_policy if decision_policy is not None else None,
                    model_metadata=model_metadata))
    if decision_policy is not None:
        decision_policy.begin_episode(size=size, start=env.start.copy(),
                                      goal=env.goal.copy(), seed=seed)
    history, topology_history = deque(maxlen=stability_window), deque(maxlen=stability_window)
    detailed_poses = set()
    detail_scans = detail_new_cells = 0

    def pose_key():
        return tuple(np.round(robot.pos.astype(float), 4))

    def scan_robot(request_detail=False):
        nonlocal detail_scans, detail_new_cells
        use_detail = bool(detail_scan and request_detail and pose_key() not in detailed_poses)
        if use_detail:
            detailed_poses.add(pose_key())
            detail_scans += 1
            scan = profiler.call('sensing', sensor.scan, robot.pos, detail=True)
            # Count only unknown cells obtained by EXTRA rays, not cells that
            # the ordinary scan would have observed at the same pose anyway.
            detail_new_cells += sum(mapping.grid[y, x] == -1 for x, y in sensor.last_extra_cells)
        else:
            scan = profiler.call('sensing', sensor.scan, robot.pos)
        return scan

    last_scan = scan_robot()
    profiler.call('mapping', mapping.update, last_scan, sensor.changed_cells)
    detector.record_motion(robot.pos)
    target, route = None, deque()
    mode, status = 'explore', 'step_limit'
    exploration_modes = ('explore', 'goal_search')
    return_reason = None
    goal_invalid_reason = None
    completion_reason, coverage_at_switch = None, None
    remaining_gain_at_switch = None
    residual_cells_at_switch = 0
    failed_selection, failed_goal_map = None, None
    selections = replans = 0
    total_path_length = 0.0
    abandoned_low_gain = deferred_audits = 0
    cached_signature, cached_observation = None, None
    observation_step = 0
    motion_rejections = 0
    stalled_steps = 0
    stage_events = []
    exploration_audit_signature = None
    exploration_reopens = 0

    def observe(new_cells=0):
        nonlocal cached_signature, cached_observation
        signature = mapping.grid.tobytes()
        if signature != cached_signature:
            clusters = profiler.call('frontier', detector.detect, mapping.grid)
            nodes, _ = profiler.call('topology', topology.build, mapping.grid)
            centers = [c.mean(axis=0) for c in clusters]
            coverage = float(np.mean(mapping.grid != -1))
            cached_observation = clusters, centers, nodes, coverage
            cached_signature = signature
        clusters, centers, nodes, coverage = cached_observation
        # A distance to the final goal is deliberately NOT stage evidence.
        # Unknown gain is kept unknown until selection or an active-view check.
        gain = (detector.max_gain if detector.selection_exhaustive
                and detector.revision == hash(signature) else None)
        stage = stages.update(robot.pos, nodes, coverage, env.goal,
                              timestep=observation_step, new_cells=new_cells,
                              frontier_count=len(clusters), best_information_gain=gain,
                              topology_snapshot=topology.snapshot,
                              exploration_finished=exploration_audit_signature == signature,
                              navigating=mode in ('navigate', 'return'))
        if not stage_events or stage != stage_events[-1]['stage']:
            stage_events.append(dict(step=observation_step, stage=int(stage),
                                     coverage=coverage, mode=mode))
        return clusters, centers, nodes, coverage, stage

    def route_valid():
        if not route:
            return False
        # After shortening, free endpoints alone do not make a segment safe.
        return astar.path_is_free(robot.pos, route, mapping.grid)

    def motion_path(grid_path):
        return profiler.call('path_smoothing', astar.smooth_path, robot.pos, grid_path, mapping.grid)

    def topology_state():
        return {**topology.snapshot, 'node_ids': list(topology.node_ids),
                'node_kinds': list(topology.node_kinds),
                'nodes': [point.tolist() for point in topology.nodes],
                'edge_ids': [list(edge) for edge in topology.edge_ids]}

    def select_viewpoint(*, exhaustive=False, allow_low_gain=False, goal=None,
                         context_stage=None):
        if decision_policy is not None:
            # A selection after this step's scan starts at observation_step;
            # the just-finished physical action retains its earlier step index.
            # This makes post-hoc semi-MDP reward intervals unambiguous.
            decision_policy.update_context(
                step=observation_step, goal=env.goal.copy(), start=env.start.copy(),
                stage=stage if context_stage is None else context_stage,
                topology=topology_state(), mode=mode)
        return profiler.call('selection', detector.select_viewpoint,
                             robot.pos, clusters, mapping.grid, sensor, astar,
                             exhaustive=exhaustive, allow_low_gain=allow_low_gain,
                             goal=goal)

    def return_to_start(reason):
        nonlocal mode, target, route, status, return_reason, replans
        return_reason = reason
        mode, target = 'return', np.asarray(env.start, float).copy()
        path = motion_path(profiler.call('astar', astar.search, robot.pos, target, mapping.grid))
        replans += 1
        route = deque(path[1:])
        print(f'Returning to start: {reason}; start={target}; '
              f'route_length={astar.path_length(robot.pos, route):.2f}')
        if not path:
            # Report failure explicitly rather than moving through unknown
            # space or looping. In this static maze the travelled path is free.
            status, target = 'return_path_unavailable', None

    clusters, centers, nodes, coverage, stage = observe()
    replay_history = None
    if (render and view == '3d') or replay_output is not None:
        from visual_history import ExplorationHistory
        replay_history = ExplorationHistory(env.size, env.start, env.goal)
        replay_history.set_analysis({
            'status': 'recording', 'sensor_range': float(sensor.range),
            'sensor_rays': int(sensor.num_rays),
            'detail_sensor_rays': len(sensor.detail_directions) if detail_scan else sensor.num_rays,
            'detail_scan_policy': 'once per observation pose and final local audit' if detail_scan else 'disabled',
            'pose_source': 'ideal simulator coordinates; no localization estimator',
            'heading_definition': 'display body yaw at accepted control-step endpoint',
        })

    def record_frame(step, elapsed):
        if replay_history is None:
            return
        # The displayed plan is exactly the active controller route. This does
        # not search a hypothetical goal path or request an extra sensor scan.
        planned_path = (np.asarray([robot.pos] + list(route), dtype=float)
                        if target is not None else np.empty((0, 2), dtype=float))
        profiler.call('recording', replay_history.append,
            step=step, robot=robot.pos, grid=mapping.grid,
            confidence=mapping.confidence, observation_count=mapping.observation_count,
            scan=last_scan, planned_path=planned_path, frontiers=centers,
            target=target, mode=mode, stage=stage, coverage=coverage,
            elapsed=elapsed, path_length=total_path_length)

    record_frame(0, 0.0)
    viewer = None
    if render and view == '3d':
        # Start the 3D window only after the blank goal picker has completed.
        # The renderer receives the observed grid, never the environment map.
        from viewer_3d import Maze3DViewer
        viewer = Maze3DViewer(env.size, env.start, env.goal,
                             wall_height=wall_height, motion_speed=motion_speed,
                             fps=render_fps, wall_material=wall_material)
        viewer.attach_history(replay_history, inspector=inspector)

    def render_frame():
        if not render:
            return True
        if viewer is not None:
            viewer.set_frame(replay_history.frames[-1])
            return profiler.call('display', viewer.render,
                robot.pos, mapping.grid, frontiers=centers,
                path=env.path_history, target=target)
        profiler.call('display', env.render, robot.pos, mapping.grid, centers)
        return True

    try:
        print(f'Start={robot.pos} goal={env.goal} '
              f'straight_distance={np.linalg.norm(robot.pos-env.goal):.1f}')
        print('Coverage mode: '+('complete' if complete_coverage else
              (f'skip tiny residual regions (at most {residual_cell_limit} cells); preserve goal recovery'
               if exploration_policy != 'legacy' else 'legacy coverage threshold')))
        began = perf_counter()
        if not render_frame():
            status, completion_reason = 'window_closed', 'simulation_window_closed'
        # Once return begins, reserve enough steps for a simple known-free route
        # home even if the exploration budget has just been reached.
        for step in range(max_steps + mapping.grid.size):
            if status == 'window_closed' or (viewer is not None and not viewer.is_running()):
                status, completion_reason = 'window_closed', 'simulation_window_closed'
                print('Simulation window closed; stopping and saving the collected trajectory.')
                break
            if mode != 'return' and goal_invalid_reason is None:
                reason = goal_unreachable_reason(env.goal, mapping.grid,
                                                  robot.pos if target is None else None)
                if reason is not None:
                    goal_invalid_reason = reason
                    if return_on_invalid_goal or mode != 'explore':
                        return_to_start(reason)
                    else:
                        # A blocked terminal goal does not mean the rest of the
                        # reachable environment has been explored. Record the
                        # outcome and finish useful exploration before returning.
                        print(f'Goal unavailable: {reason}; continuing main exploration before returning to start')
            if step >= max_steps and mode != 'return':
                if goal_invalid_reason is not None:
                    completion_reason = 'exploration_step_limit_before_return'
                    return_to_start(goal_invalid_reason)
                else:
                    break
            planning_goal = env.start if goal_invalid_reason is not None else env.goal
            history.append(coverage)
            topology_history.append(topology.structure_change_total)
            stable = len(history) == stability_window and history[-1]-history[0] < 0.005
            topology_stable = (len(topology_history) == stability_window and
                               topology_history[-1]-topology_history[0] <= 1)
            finished = False
            request_detail = False
            # Keep a valid route until its observation value falls. Do not rescore
            # all global candidates on every motor step.
            if mode in exploration_modes and target is not None:
                gain = detector.information_gain(target, mapping.grid, sensor)
                if gain == 0:
                    detector.mark_reached(target)
                    target, route = None, deque()
                elif mode == 'explore' and not complete_coverage and (
                        detector.is_residual_target(target, mapping.grid, sensor)
                        if exploration_policy != 'legacy' else
                        not detector.route_worthwhile(gain, astar.path_length(robot.pos, route))):
                    # Mapping en route can make the old destination redundant.
                    # Do not finish an expensive approach just for one last cell.
                    abandoned_low_gain += 1
                    target, route = None, deque()
            if target is not None and not route_valid():
                path = motion_path(profiler.call('astar', astar.search, robot.pos, target, mapping.grid))
                replans += 1
                route = deque(path[1:])
                if not path:
                    if mode == 'navigate':
                        mode = 'goal_search'
                    elif mode == 'return':
                        status = 'return_path_unavailable'
                    else:
                        detector.mark_failed(target)
                    target = None

            if mode in exploration_modes and target is None:
                if failed_selection != cached_signature:
                    exhaustive = coverage >= coverage_threshold and stable and topology_stable
                    target = select_viewpoint(exhaustive=exhaustive,
                                              allow_low_gain=complete_coverage or mode == 'goal_search', goal=planning_goal)
                    selections += 1
                    if target is None and not exhaustive:
                        # Sparse candidate sampling and preferred clearance must
                        # never be mistaken for exhaustion of reachable space.
                        target = select_viewpoint(exhaustive=True,
                                                  allow_low_gain=complete_coverage or mode == 'goal_search', goal=planning_goal)
                        selections += 1
                        exhaustive = True
                    deferred_only = target is None and detector.deferred_count > 0
                    if deferred_only and mode == 'explore':
                        deferred_audits += 1
                        if not complete_coverage and (detector.ignored_only or
                                                       coverage >= coverage_threshold-coverage_slack):
                            # Tiny residues are explicitly optional regardless of
                            # the overall grid coverage (which also counts walls).
                            finished = True
                            completion_reason = ('tiny_residual_regions_skipped' if detector.ignored_only else
                                                 'residual_frontiers_exceed_detour_budget')
                        else:
                            # Sparse frontiers can hide a corridor. Below the
                            # coverage floor, do not mistake deferral for completion.
                            target = select_viewpoint(exhaustive=True, allow_low_gain=True, goal=planning_goal)
                            selections += 1
                            deferred_only = target is None and detector.deferred_count > 0
                    if exhaustive and mode == 'explore':
                        if target is None and not deferred_only:
                            finished = True
                            completion_reason = 'reachable_observation_poses_exhausted'
                        elif exploration_policy == 'legacy' and not complete_coverage and coverage >= coverage_threshold and stable and topology_stable and detector.max_gain <= low_gain:
                            finished = True
                            completion_reason = 'coverage_target_and_global_low_gain'
                    route = deque(motion_path(detector.best_path)[1:])
                    # Deferred targets must remain available during goal_search;
                    # an unknown goal is not unreachable because cleanup was costly.
                    failed_selection = cached_signature if target is None and not deferred_only else None

            # Before retiring optional patches, try one real denser scan from
            # the CURRENT pose. This is a recorded zero-motion observation,
            # never a trip to a tiny island and never a repeated idle loop.
            if (mode == 'explore' and finished and detail_scan
                    and pose_key() not in detailed_poses):
                finished, request_detail = False, True
                failed_selection = None
                completion_reason = None

            # Only a global audit at a target-selection boundary may finish
            # exploration. Never interrupt a useful route while crossing known
            # corridors just because recent coverage growth is temporarily zero.
            if mode == 'explore' and finished:
                # An exploration audit that ignored residues does not prove goal
                # recovery is exhausted. Permit an unfiltered recovery selection
                # if the goal still has no known-free route.
                failed_selection = None
                exploration_audit_signature = cached_signature
                coverage_at_switch = coverage
                remaining_gain_at_switch = detector.max_gain
                residual_cells_at_switch = len(detector.ignored_unknown_cells)
                print(f'Exploration finish: {completion_reason}; coverage={coverage:.3f}; '
                      f'global_gain={detector.max_gain}; skipped_residual_cells={residual_cells_at_switch}')
                if goal_invalid_reason is not None:
                    return_to_start(goal_invalid_reason)
                else:
                    mode = 'goal_search'
            if mode == 'goal_search' and failed_goal_map != cached_signature:
                path = motion_path(profiler.call('astar', astar.search, robot.pos, env.goal, mapping.grid))
                replans += 1
                if path:
                    mode, target, route = 'navigate', np.asarray(env.goal, float).copy(), deque(path[1:])
                    print(f'Navigating to goal: route_length={astar.path_length(robot.pos, route):.2f}')
                else:
                    # Keep exploring instead of retrying an unknown goal each tick.
                    failed_goal_map = cached_signature
            if mode == 'goal_search' and target is None and failed_selection == cached_signature:
                # A full viewpoint audit found no remaining observation position,
                # and no safe route to the goal exists. Return rather than idle.
                # This is an inconclusive goal, not proof that unknown means wall.
                return_to_start('no_safe_goal_route_after_exploration')

            action_mode = mode
            state = profiler.call('state', get_state, robot, mapping.grid, stage, centers, nodes)
            old_pos, old_coverage = robot.pos.copy(), coverage
            old_topology = topology_state()
            rejected_motion = False
            movement_started = perf_counter()
            if target is not None:
                # Later scans can reveal a direct line past a previously needed
                # corner. Only remove anchors when the whole shortcut is safe.
                route = deque(astar.shortcut_path(robot.pos, route, mapping.grid))
                destination = np.asarray(route[0] if route else target, float)
                # Execute real continuous motion, not a cosmetic plot shortcut.
                # Check both the planned segment and the float32 movement result.
                if astar.motion_is_free(robot.pos, destination, mapping.grid):
                    robot.move_to(destination, step=1.0)
                    if not astar.motion_is_free(old_pos, robot.pos, mapping.grid):
                        robot.pos = old_pos.copy()
                        route.clear()
                        rejected_motion = True
                    if route and np.linalg.norm(robot.pos-destination) <= 1e-5:
                        route.popleft()
                    if np.linalg.norm(robot.pos-old_pos) > 1e-6:
                        detector.record_motion(robot.pos)
                        if render:
                            # Keep every accepted step for smooth 3D playback and
                            # for 2D plots that refresh less often.
                            env.path_history.append(robot.pos.copy())
                else:
                    route.clear()
                    rejected_motion = True
                # Fractional diagonal steps need an exact final alignment rather
                # than stopping up to 0.1 cell before the displayed target.
                if np.linalg.norm(robot.pos-target) <= 1e-5:
                    if mode == 'navigate':
                        status = 'goal_reached'
                    elif mode == 'return':
                        status = 'returned_to_start'
                    else:
                        detector.mark_reached(target)
                        request_detail = True
                    target, route = None, deque()

            profiler.record('motion', perf_counter()-movement_started)
            last_scan = scan_robot(request_detail)
            profiler.call('mapping', mapping.update, last_scan, sensor.changed_cells)
            detector.set_dynamic_changes(mapping.changed_cells)
            observation_step = step + 1
            new_cells = int(np.count_nonzero(mapping.grid != -1)-round(old_coverage*mapping.grid.size))
            clusters, centers, nodes, coverage, next_stage = observe(new_cells=new_cells)
            if (mode == 'navigate' and new_cells > 0 and clusters
                    and status in ('step_limit', 'goal_reached')):
                # A completion certificate belongs to one observation map.
                # Newly revealed useful regions can reopen exploration during
                # the trip to the terminal goal; tiny residues remain optional.
                reopened_target = select_viewpoint(exhaustive=True,
                    allow_low_gain=complete_coverage, goal=env.goal, context_stage=next_stage)
                selections += 1
                if reopened_target is not None:
                    exploration_reopens += 1
                    mode, status = 'explore', 'step_limit'
                    target = reopened_target
                    route = deque(motion_path(detector.best_path)[1:])
                    completion_reason = None
                    exploration_audit_signature = None
                    failed_selection = failed_goal_map = None
                    print('New useful observation region discovered; resuming exploration before final navigation.')
                else:
                    exploration_audit_signature = cached_signature
            action = robot.pos-old_pos
            # Sum accepted physical displacements, including diagonals and the
            # final short alignment. Rejected moves/idle frames contribute zero.
            total_path_length += float(np.linalg.norm(action.astype(np.float64)))
            reward = float((coverage-old_coverage)*mapping.grid.size-0.05*np.linalg.norm(action))
            if rejected_motion:
                motion_rejections += 1
                reward -= 1.
                if mode in exploration_modes and target is not None:
                    detector.mark_failed(target)
                    target, route = None, deque()
            stalled_steps = stalled_steps + 1 if np.linalg.norm(action) < 1e-6 and new_cells == 0 else 0
            if stalled_steps >= 12 and status == 'step_limit':
                # A finite failure outcome is preferable to an unbounded idle loop.
                status, completion_reason = 'no_progress', 'no_motion_or_new_observation_for_12_steps'
            if status == 'goal_reached':
                reward += 10.
            next_state = profiler.call('state', get_state, robot, mapping.grid, next_stage, centers, nodes)
            dataset.add(state, action.copy(), reward, next_state, stage,
                        mode=action_mode, next_mode=mode, new_cells=new_cells, motion_rejected=rejected_motion,
                        topology=old_topology, next_topology=topology_state())
            if decision_policy is not None:
                decision_policy.observe_transition(
                    reward=reward, step=step, mode=action_mode, next_mode=mode,
                    new_cells=new_cells, motion_rejected=rejected_motion)
            stage = next_stage
            record_frame(step + 1, perf_counter() - began)
            if step % 20 == 0:
                print(f'step={step} mode={mode} robot={robot.pos} target={target} '
                      f'coverage={coverage:.3f} clusters={len(clusters)} '
                      f'goal_dist={np.linalg.norm(robot.pos-env.goal):.2f} selections={selections} '
                      f'selection={detector.best_kind} gain={detector.best_gain} '
                      f'deferred={detector.deferred_count}')
            # Animate every 3D control step; only the 2D plot is throttled.
            if render and (viewer is not None or step % max(1, render_every) == 0):
                if not render_frame() and status == 'step_limit':
                    status, completion_reason = 'window_closed', 'simulation_window_closed'
            if status in ('goal_reached', 'returned_to_start', 'return_path_unavailable', 'window_closed', 'no_progress'):
                print(f'{status}: robot={robot.pos}; goal={env.goal}; start={env.start}')
                break  # Include the terminal transition in the dataset above.
        if mode == 'return' and status == 'step_limit':
            status = 'return_step_limit'
        if render and status != 'window_closed':
            if not render_frame() and status == 'step_limit':
                status, completion_reason = 'window_closed', 'simulation_window_closed'
        failure_reason = (None if status == 'goal_reached' else
                          return_reason if status == 'returned_to_start' else
                          'exploration_or_navigation_budget_exhausted' if status == 'step_limit' else
                          'return_budget_exhausted' if status == 'return_step_limit' else
                          'no_motion_or_new_observation_for_12_steps' if status == 'no_progress' else status)
        dataset.finalize(status, failure_reason=failure_reason,
                         failure_penalty=-10. if status in ('returned_to_start', 'return_path_unavailable', 'no_progress') else 0.)
        if decision_policy is not None:
            decision_policy.end_episode(
                status=status, terminal=dataset.metadata['terminal'],
                timeout=dataset.metadata['timeout'], truncated=dataset.metadata['truncated'],
                failure_reason=failure_reason,
                final_penalty=(dataset.data[-1].get('episode_end_penalty', 0.)
                               if dataset.data else 0.))
        replay_file = None
        if replay_history is not None:
            replay_history.set_analysis({**replay_history.analysis, 'status': status,
                                         'detail_scans': detail_scans,
                                         'detail_new_cells': int(detail_new_cells),
                                         'runtime_profile': profiler.summary(),
                                         'selection_diagnostics': dict(getattr(detector, 'decision_counts', {}))})
            replay_path = (Path(replay_output) if replay_output is not None else
                           Path(output).with_suffix('.replay.npz') if output is not None else None)
            if replay_path is not None:
                replay_history.save(replay_path)
                replay_file = str(replay_path)
                print(f'Exploration replay saved: {replay_file}')
        dataset.metrics = dict(selections=selections, replans=replans,
                               exploration_policy=exploration_policy,
                               highlevel_policy=behavior_policy if decision_policy is not None else None,
                               model_metadata=model_metadata,
                               complete_coverage_requested=bool(complete_coverage),
                               residual_cell_limit=residual_cell_limit,
                               residual_unknown_cells_at_switch=residual_cells_at_switch,
                               goal_invalid_reason=goal_invalid_reason,
                               return_on_invalid_goal=bool(return_on_invalid_goal),
                               view=view if render else 'headless',
                               replay_file=replay_file,
                               total_path_length=total_path_length,
                               seconds=perf_counter()-began,
                               goal_distance=float(np.linalg.norm(robot.pos-env.goal)),
                               start_distance=float(np.linalg.norm(robot.pos-env.start)),
                               return_reason=return_reason,
                               abandoned_low_gain=abandoned_low_gain, deferred_audits=deferred_audits,
                               completion_reason=completion_reason,
                               coverage_at_goal_switch=coverage_at_switch,
                               remaining_gain_at_goal_switch=remaining_gain_at_switch)
        dataset.metrics.update(detail_scan_enabled=bool(detail_scan), detail_scans=detail_scans,
                               detail_new_cells=int(detail_new_cells),
                               map_seed=seed, robot_radius=robot_radius, safety_margin=safety_margin,
                               motion_rejections=motion_rejections, stage_events=stage_events,
                               exploration_reopens=exploration_reopens,
                               topology_changes=topology.structure_change_total,
                               selection_diagnostics=dict(getattr(detector, 'decision_counts', {})),
                               runtime_profile=profiler.summary())
        print(f'Finished: {status}; coverage={coverage:.3f}; transitions={len(dataset.data)}')
        print(f'Total path length: {total_path_length:.3f} grid units')
        print(f'Detail scans: {detail_scans}; additional unknown cells observed: {detail_new_cells}')
        profiler.print_summary()
        # Persist collected data before a potentially lengthy offline reference
        # calculation; an interrupted evaluator must not lose the trajectory.
        if output is not None:
            dataset.save(str(Path(output)))
        if benchmark and status == 'window_closed':
            print('Offline coverage comparison skipped: the simulation was stopped before completion.')
            dataset.metrics['coverage_benchmark_skipped'] = 'simulation_window_closed'
        elif benchmark:
            # This is the only navigation-code access to ground truth. The run
            # and dataset collection have ENDED; nothing is fed back to planning.
            print('Computing offline full-map radar-coverage route (start -> cover -> goal)...', flush=True)
            from coverage_benchmark import CoverageBenchmark, print_benchmark
            evaluation = CoverageBenchmark(env.map, env.start, env.goal,
                                           sensor.range, sensor.detail_directions if detail_scan else sensor.directions,
                                           robot_radius=robot_radius, safety_margin=safety_margin)
            result = evaluation.calculate(total_path_length, mapping.grid,
                                          status == 'goal_reached', benchmark_seconds)
            dataset.metrics['coverage_benchmark'] = result
            print_benchmark(result)
            if replay_history is not None:
                # Scalar post-run evaluation is for analysis only. Do not
                # expose the true grid or offline reference route to replay,
                # sensing, goal selection, or the online navigation loop.
                summary = {}
                for name, value in result.items():
                    if isinstance(value, np.generic):
                        value = value.item()
                    if value is None or type(value) in (str, bool, int, float):
                        summary[name] = value
                replay_history.set_analysis({**replay_history.analysis,
                                             'coverage_benchmark': summary})
                if replay_file is not None:
                    replay_history.save(replay_file)
                    print('Replay updated with offline path-comparison metrics.')
        if output is not None:
            dataset.save_metadata(str(Path(output)))
        if render and status != 'window_closed' and viewer is not None:
            print('Simulation finished. Close the 3D window to exit.')
            viewer.wait_until_closed()
        elif render and status != 'window_closed':
            # Keep the final pose visible after saving data; close the figure to exit.
            import matplotlib.pyplot as plt
            print('Simulation finished. Close the plot window to exit.')
            plt.show(block=True)
        return status, coverage, dataset
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=80)
    parser.add_argument('--max-steps', type=int, default=3000)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--view', choices=('2d', '3d'), default='3d',
                        help='Display mode: MuJoCo 3D (default) or the original 2D plot. Ignored with --headless.')
    parser.add_argument('--wall-height', type=float, default=2.5,
                        help='Wall height in the 3D viewer, in metres (default: 2.5).')
    parser.add_argument('--material', choices=('stone', 'metal'), default='stone',
                        help='Wall surface material in the 3D viewer (default: stone).')
    parser.add_argument('--no-inspector', action='store_true',
                        help='Hide the map, confidence and replay information panel.')
    parser.add_argument('--replay-output',
                        help='Save observed-map replay to this file; also supports headless runs.')
    parser.add_argument('--replay', metavar='PATH',
                        help='View a saved exploration replay without creating a maze or running navigation.')
    parser.add_argument('--speed', type=float, default=32.0,
                        help='3D playback speed in grid units/second (default: 32). Does not change navigation; ignored with --headless.')
    parser.add_argument('--fps', type=float, default=60,
                        help='3D playback frame rate from 1 to 240 (default: 60). Ignored with --headless.')
    parser.add_argument('--auto-goal', action='store_true',
                        help='Skip mouse selection and use an automatically sampled goal.')
    parser.add_argument('--coverage-threshold', type=float, default=0.95)
    parser.add_argument('--coverage-slack', type=float, default=0.01,
                        help='Legacy coverage margin for low-gain patches. Tiny-residue skipping is independent; use --complete-coverage to require full coverage.')
    parser.add_argument('--goal-min-distance', type=float)
    parser.add_argument('--render-every', type=int, default=8,
                        help='Refresh the 2D plot every N control steps (default: 8). The 3D view animates every step.')
    parser.add_argument('--benchmark-seconds', type=float, default=3.0,
                        help='Offline exact-search time limit, excluding reference-route construction. Large maps may return an approximate reference.')
    parser.add_argument('--no-coverage-benchmark', action='store_true',
                        help='Skip the post-run full-map coverage-route comparison.')
    parser.add_argument('--exploration-policy', choices=('tour','legacy','nearest','gain','balanced'), default='tour',
                        help='tour default; nearest/gain/balanced are shared-candidate S1/S2/S3 comparisons.')
    parser.add_argument('--highlevel-checkpoint', metavar='PATH',
                        help='Load a learned viewpoint selector; A* still executes all safe motion. Uses the balanced common candidate generator.')
    parser.add_argument('--robot-radius', type=float, default=0.2, help='Physical collision radius in grid units.')
    parser.add_argument('--safety-margin', type=float, default=0.05)
    parser.add_argument('--stability-window', type=int, default=50)
    parser.add_argument('--history-window', type=int, default=200)
    parser.add_argument('--policy-weights', nargs=4, type=float, default=(1.,.35,.2,.25),
                        metavar=('INFO','DISTANCE','RISK','REVISIT'))
    parser.add_argument('--normalization-scales', nargs=4, type=float, default=(64.,40.,1.,1.),
                        metavar=('INFO','DISTANCE','RISK','REVISIT'))
    parser.add_argument('--complete-coverage', action='store_true', default=None,
                        help='Explicitly revisit tiny residual regions for complete coverage; disabled by default.')
    parser.add_argument('--residual-cell-limit', type=int, default=6,
                        help='Skip low-gain unknown regions of at most this many cells; 0 disables this filter.')
    parser.add_argument('--no-detail-scan', action='store_true',
                        help='Disable the extra interleaved local rays at observation stops (for comparison).')
    parser.add_argument('--return-on-invalid-goal', action='store_true',
                        help='Return immediately when the goal is proven unreachable. By default finish main exploration first, then return.')
    parser.add_argument('--output', default='viewpoint_dataset.pkl')
    args = parser.parse_args()
    if args.replay:
        if args.headless:
            parser.error('--replay cannot be combined with --headless')
        from viewer_3d import replay_session
        replay_session(args.replay, speed=args.speed, fps=args.fps,
                       wall_height=args.wall_height, wall_material=args.material,
                       inspector=not args.no_inspector)
    else:
        decision_policy = None
        if args.highlevel_checkpoint is not None:
            from offline_rl.highlevel_adapter import HighLevelSelector
            decision_policy = HighLevelSelector.from_checkpoint(args.highlevel_checkpoint)
        run(size=args.size, max_steps=args.max_steps, render=not args.headless,
            seed=args.seed, coverage_threshold=args.coverage_threshold, output=args.output,
            goal_min_distance=args.goal_min_distance, render_every=args.render_every,
            manual_goal=not args.headless and not args.auto_goal, coverage_slack=args.coverage_slack,
            benchmark=not args.no_coverage_benchmark, benchmark_seconds=args.benchmark_seconds,
            exploration_policy=args.exploration_policy, complete_coverage=args.complete_coverage,
            residual_cell_limit=args.residual_cell_limit, return_on_invalid_goal=args.return_on_invalid_goal,
            view=args.view, wall_height=args.wall_height,
            motion_speed=args.speed, render_fps=args.fps, replay_output=args.replay_output,
            inspector=not args.no_inspector, wall_material=args.material,
            detail_scan=not args.no_detail_scan, robot_radius=args.robot_radius,
            safety_margin=args.safety_margin, stability_window=args.stability_window,
            history_window=args.history_window, policy_weights=args.policy_weights,
            normalization_scales=args.normalization_scales, decision_policy=decision_policy)
