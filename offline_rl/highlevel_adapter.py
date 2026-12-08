"""Learn a viewpoint choice; leave safe route execution to the existing A*.

Candidate geometry and features use the belief grid only. A deterministic
spatial shortlist is shared by all behavior, learned and comparison policies.
Option transitions are assembled using actual motor-step indices, including
selection calls after sensing but before that step's reward is recorded.
"""
from pathlib import Path
import hashlib
import numpy as np

MAX_CANDIDATES = 32
CONTEXT_DIM = 22
CANDIDATE_DIM = 16
MODES = ('explore', 'goal_search', 'navigate', 'return')
FEATURE_SPEC = dict(version=1, max_candidates=MAX_CANDIDATES,
    context_dim=CONTEXT_DIM, candidate_dim=CANDIDATE_DIM,
    context=['known_fraction', 'robot_x', 'robot_y', 'goal_dx', 'goal_dy',
        'start_dx', 'start_dy', 'stage_0', 'stage_1', 'stage_2', 'stage_3',
        'explore', 'goal_search', 'navigate', 'return', 'topology_nodes',
        'topology_edges', 'topology_junctions', 'topology_endpoints',
        'previous_direction_x', 'previous_direction_y', 'map_size'],
    candidate=['gain', 'path_cost', 'risk', 'revisit', 'robot_dx', 'robot_dy',
        'goal_dx', 'goal_dy', 'euclidean_cost', 'goal_progress',
        'nearest_topology_distance', 'local_unknown_fraction', 'recovery',
        'heading_continuity', 'gain_per_cost', 'local_obstacle_fraction'],
    shortlist='nearest seed then geometric farthest-point; coordinate tie-break; no utility ranking')


def spatial_shortlist(candidates, robot_pos, limit=MAX_CANDIDATES):
    order = sorted(range(len(candidates)), key=lambda i: tuple(candidates[i]['position']))
    if len(order) <= limit:
        return order
    positions = np.asarray([candidates[i]['position'] for i in order], float)
    selected = [int(np.argmin(np.sum((positions-robot_pos)**2, axis=1)))]
    nearest = np.sum((positions-positions[selected[0]])**2, axis=1)
    while len(selected) < limit:
        nearest[selected] = -1
        chosen = int(np.argmax(nearest))
        selected.append(chosen)
        nearest = np.minimum(nearest, np.sum((positions-positions[chosen])**2, axis=1))
    return sorted((order[i] for i in selected), key=lambda i: tuple(candidates[i]['position']))


def encode_candidates(robot_pos, rows, grid, context, previous_direction):
    size = len(grid)
    scale = float(max(size-1, 1))
    robot = np.asarray(robot_pos, float)
    goal = np.asarray(context['goal'], float)
    start = np.asarray(context['start'], float)
    topology = context.get('topology', {})
    nodes = np.asarray(topology.get('nodes', []), float).reshape(-1, 2)
    stage = int(np.clip(context.get('stage', 0), 0, 3))
    mode = MODES.index(context.get('mode', 'explore'))
    ctx = np.asarray([np.mean(grid != -1), *(robot/scale), *((goal-robot)/scale),
        *((start-robot)/scale), *np.eye(4)[stage], *np.eye(4)[mode],
        len(nodes)/100., len(topology.get('edge_ids', []))/150.,
        topology.get('junction_count', 0)/40., topology.get('endpoint_count', 0)/40.,
        *previous_direction, size/80.], np.float32)
    assert ctx.shape == (CONTEXT_DIM,)
    features = np.zeros((MAX_CANDIDATES, CANDIDATE_DIM), np.float32)
    mask = np.zeros(MAX_CANDIDATES, bool)
    for i, row in enumerate(rows):
        point = np.asarray(row['position'], float)
        delta = point-robot
        norm = np.linalg.norm(delta)
        x, y = np.rint(point).astype(int)
        patch = grid[max(0,y-3):min(size,y+4), max(0,x-3):min(size,x+4)]
        features[i] = [row['gain']/128., row['path_cost']/scale, row['risk'], row['revisit'],
            *(delta/scale), *((goal-point)/scale), norm/scale,
            (np.linalg.norm(goal-robot)-np.linalg.norm(goal-point))/scale,
            min(np.linalg.norm(nodes-point, axis=1), default=scale)/scale,
            np.mean(patch == -1), float(row['kind'] == 'recovery'),
            np.dot(delta/max(norm,1e-8), previous_direction),
            row['gain']/(1.+row['path_cost'])/16., np.mean(patch == 1)]
        mask[i] = True
    if not np.all(np.isfinite(ctx)) or not np.all(np.isfinite(features)):
        raise ValueError('Non-finite high-level observation')
    return dict(context=ctx, candidates=features, mask=mask)


class HighLevelSelector:
    def __init__(self, agent=None, behavior='balanced', epsilon=0., seed=0,
                 discount=.99, checkpoint=None):
        if behavior not in ('balanced', 'nearest', 'gain', 'random'):
            raise ValueError('Unknown behavior')
        if not 0 <= epsilon <= 1 or not 0 < discount <= 1:
            raise ValueError('Invalid epsilon/discount')
        self.agent, self.behavior, self.epsilon = agent, behavior, epsilon
        self.rng = np.random.default_rng(seed)
        self.discount = float(discount)
        self.name = ('learned_'+type(agent).__name__.lower() if agent else behavior)
        self.model_metadata = dict(kind='viewpoint_selection_with_AStar_execution',
            name=self.name, checkpoint=str(checkpoint) if checkpoint else None,
            epsilon=epsilon, discount=discount, feature_spec=FEATURE_SPEC,
            heuristic_choice_fallback=False)
        self.events, self.rewards, self.rows = [], [], []
        self.current = {}
        self.previous_position = None
        self.previous_direction = np.zeros(2)
        self.episode_info = {}
        self.dropped_zero_duration = self.dropped_truncated_tail = 0

    @classmethod
    def from_checkpoint(cls, path):
        import torch
        from .highlevel_model import IQL, BC
        value = torch.load(path, map_location='cpu', weights_only=False)
        if value.get('schema_version') != 1 or value.get('feature_spec') != FEATURE_SPEC:
            raise ValueError('Checkpoint is not a compatible high-level viewpoint policy')
        algorithm = value['algorithm']
        agent_cls = {'iql': IQL, 'bc': BC}[algorithm]
        agent = agent_cls(**value['model']['config'], device='cpu')
        agent.load_state_dict(value['model'])
        policy = cls(agent=agent, discount=value['discount'], checkpoint=path)
        policy.model_metadata['checkpoint_sha256'] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return policy

    def begin_episode(self, size, start, goal, seed, **unused):
        self.events, self.rewards, self.rows = [], [], []
        self.current = dict(goal=np.asarray(goal), start=np.asarray(start), stage=0,
                            mode='explore', topology={}, step=0)
        self.episode_info = dict(size=int(size), seed=int(seed), start=list(map(float,start)),
                                 goal=list(map(float,goal)))
        self.previous_position = np.asarray(start, float)
        self.previous_direction = np.zeros(2)
        self.dropped_zero_duration = self.dropped_truncated_tail = 0

    def update_context(self, **context):
        self.current.update(context)

    def select(self, robot_pos, candidates, grid, sensor, detector, astar):
        if not candidates:
            raise ValueError('Selector cannot choose from an empty candidate set')
        delta = np.asarray(robot_pos)-self.previous_position
        if np.linalg.norm(delta) > 1e-8:
            self.previous_direction = delta/np.linalg.norm(delta)
        self.previous_position = np.asarray(robot_pos, float).copy()
        selected = spatial_shortlist(candidates, robot_pos)
        rows = [candidates[i] for i in selected]
        observation = encode_candidates(robot_pos, rows, grid, self.current, self.previous_direction)
        if self.agent is not None:
            action = int(self.agent.act(observation))
        elif self.behavior == 'random' or self.rng.random() < self.epsilon:
            action = int(self.rng.integers(len(rows)))
        else:
            scores = [(row['gain']/64.-.35*row['path_cost']/40.-.2*row['risk']-.25*row['revisit']
                       if self.behavior == 'balanced' else -row['path_cost']
                       if self.behavior == 'nearest' else row['gain']) for row in rows]
            action = int(np.argmax(scores))
        if action < 0 or action >= len(rows):
            raise ValueError('Learned action selects a masked or invalid viewpoint')
        self.events.append(dict(step=int(self.current['step']), observation=observation,
            action=action, position=list(map(float,rows[action]['position'])),
            candidate_positions=[list(map(float,r['position'])) for r in rows],
            candidate_count=len(rows), source_candidate_count=len(candidates),
            stage=int(self.current['stage']), mode=self.current['mode']))
        return selected[action]

    def observe_transition(self, reward, step, **unused):
        if int(step) != len(self.rewards):
            raise ValueError(f'Motor step discontinuity: {step} vs {len(self.rewards)}')
        if not np.isfinite(reward):
            raise ValueError('Nonfinite option reward')
        self.rewards.append(float(reward))

    def end_episode(self, status, terminal, timeout, truncated, final_penalty=0., **unused):
        self.episode_info.update(status=status, terminal=bool(terminal), timeout=bool(timeout),
                                 truncated=bool(truncated), motor_steps=len(self.rewards))
        if self.rewards:
            self.rewards[-1] += float(final_penalty)
        # Multiple audits can choose at one motor index. Only the last such
        # choice was executed. Never fabricate an option with duration zero.
        events = []
        for event in self.events:
            if terminal and event['step'] >= len(self.rewards):
                self.dropped_zero_duration += 1
                continue
            if events and event['step'] < events[-1]['step']:
                raise ValueError('Decision step order is not causal')
            if events and event['step'] == events[-1]['step']:
                events[-1] = event
                self.dropped_zero_duration += 1
            else:
                events.append(event)
        self.rows = []
        for i, event in enumerate(events):
            next_event = events[i+1] if i+1 < len(events) else None
            end = next_event['step'] if next_event else len(self.rewards)
            begin = event['step']
            duration = end-begin
            if duration <= 0:
                self.dropped_zero_duration += 1
                continue
            if not next_event and not terminal:
                # No next decision/candidate set was observed at interruption.
                # Drop this censored option, not its earlier valid transitions.
                self.dropped_truncated_tail += 1
                continue
            obs = event['observation']
            nxt = next_event['observation'] if next_event else {k: np.zeros_like(v) for k,v in obs.items()}
            discounted = sum((self.discount**j)*r for j,r in enumerate(self.rewards[begin:end]))
            self.rows.append(dict(**{k:v.copy() for k,v in obs.items()},
                **{'next_'+k:v.copy() for k,v in nxt.items()}, actions=event['action'],
                rewards=discounted, raw_rewards=sum(self.rewards[begin:end]),
                discounts=self.discount**duration, terminals=bool(not next_event and terminal),
                duration=duration, step=begin, end_step=end, stages=event['stage']))
        self.episode_info.update(decisions=len(events), retained_options=len(self.rows),
            zero_duration_dropped=self.dropped_zero_duration,
            censored_tail_dropped=self.dropped_truncated_tail,
            raw_return=sum(self.rewards), model_metadata=self.model_metadata)

    def save(self, path):
        if not self.rows:
            raise ValueError('No complete option transitions to save')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.asarray([row[key] for row in self.rows]) for key in self.rows[0]}
        import json
        np.savez_compressed(path, **arrays,
            metadata_json=json.dumps(self.episode_info, ensure_ascii=False),
            feature_spec_json=json.dumps(FEATURE_SPEC, sort_keys=True))
