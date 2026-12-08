"""Validate trusted exploration recordings and encode partial observations.

Input manifest schema 1::

    {"schema_version": 1, "size": 40, "episodes": [
      {"path": "run.pkl", "seed": 123, "policy": "tour", "split": "train"}
    ]}

Paths are relative to the manifest unless absolute. ``metadata_path`` is
optional and defaults to ``path.with_suffix('.metadata.json')``. Pickles must
come from this project's trusted local collector; pickle is NOT a safe format
for accepting third-party uploads. The originals are never rewritten.

Recorded dataset schema 2 contains executed displacement, not attempted motor
commands. Rejected-motion rows therefore cannot supervise Q(s, attempted_a):
they are validated and counted but excluded from learning. All other rows,
including failure and time-limit episodes, remain. Only true ``terminal``
flags suppress Bellman bootstrapping; timeouts/interruption remain truncations.

The representation adds goal/start/mode, previous executed displacement and
causal visit counts to the original belief map. It is explicitly a history-
summary approximation for a partially observed task, NOT a proven Markov
state, pose estimator, or access to the environment's ground-truth map.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

try:
    from ..dataset import split_for_seed
except ImportError:  # ``offline_rl`` imported with exploration_2d on sys.path.
    from dataset import split_for_seed


SPLITS = {"train": 0, "validation": 1, "test": 2}
MODES = ("explore", "goal_search", "navigate", "return")
ENCODING_VERSION = 1


def context_spec(size):
    """Return the exact, JSON-serializable model input contract."""
    size = _size(size)
    entries = (
        ("belief_grid", size * size, "row-major values -1 unknown, 0 free, 1 obstacle"),
        ("visit_counts", size * size, "causal count / (1 + count), row-major"),
        ("robot_xy", 2, "absolute x,y divided by size-1"),
        ("known_coverage", 1, "fraction of all grid cells currently observed"),
        ("frontier_summary", 4, "count/size^2, mean_x/(size-1), mean_y/(size-1), spread/[2*(size-1)]"),
        ("topology_summary", 3, "count/size^2, mean_x/(size-1), mean_y/(size-1)"),
        ("stage_one_hot", 4, "online stages 0,1,2,3; not a completion switch"),
        ("goal_xy", 2, "absolute x,y divided by size-1"),
        ("start_xy", 2, "absolute x,y divided by size-1"),
        ("goal_relative_xy", 2, "(goal - robot)/(size-1)"),
        ("start_relative_xy", 2, "(start - robot)/(size-1)"),
        ("mode_one_hot", 4, "explore, goal_search, navigate, return"),
        ("previous_action", 2, "previous executed dx,dy; zero at episode start"),
    )
    offset, layout = 0, []
    for name, length, meaning in entries:
        layout.append(dict(name=name, offset=offset, length=length, meaning=meaning))
        offset += length
    return dict(encoding_version=ENCODING_VERSION, size=size, feature_dim=offset,
                layout=layout, modes=list(MODES), splits=dict(SPLITS),
                state_semantics="partial-observation approximation with causal history summaries",
                action_semantics="executed displacement dx,dy, Euclidean norm <= 1 cell per step",
                reward_semantics="original collector reward, no relabeling or normalization",
                bootstrap_mask="1 - terminals; timeouts/truncated are not terminals",
                visit_semantics="one count at initial pose, then one at each accepted nonzero-motion endpoint; no stationary/rejected count",
                next_mode_semantics="recorded next_mode after the movement and observation")


def _size(size):
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 2:
        raise ValueError("size must be an integer >= 2")
    return int(size)


def _array(value, shape, name):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name}: expected finite shape {shape}, got {array.shape}")
    return array


def _point(value, size, name):
    point = _array(value, (2,), name)
    if np.any(point < 0) or np.any(point > size - 1):
        raise ValueError(f"{name}: coordinates outside the grid")
    return point


def _state(value, size, name):
    state = _array(value, (size * size + 11,), name)
    _point(state[:2], size, f"{name}.robot_xy")
    if not 0 <= state[2] <= 1:
        raise ValueError(f"{name}: coverage must be in [0,1]")
    if state[3] not in (0, 1, 2, 3):
        raise ValueError(f"{name}: stage must be one of 0,1,2,3")
    grid = state[11:].reshape(size, size)
    if not np.all(np.isin(grid, (-1, 0, 1))):
        raise ValueError(f"{name}: this encoder requires the three-valued static belief grid")
    if abs(float(state[2]) - float(np.mean(grid != -1))) > 1e-5:
        raise ValueError(f"{name}: coverage does not match the belief grid")
    if np.any(state[4:11] < 0):
        raise ValueError(f"{name}: frontier/topology summaries must be nonnegative")
    return state


def _action(value, name):
    action = _array(value, (2,), name)
    if np.linalg.norm(action.astype(np.float64)) > 1.0001:
        raise ValueError(f"{name}: displacement exceeds the one-cell action limit")
    return action


def encode_observation(state, size, goal, start, mode, previous_action, visit_counts):
    """Encode online information only; this never reads an environment map."""
    size = _size(size)
    state = _state(state, size, "state")
    goal, start = _point(goal, size, "goal"), _point(start, size, "start")
    previous_action = _action(previous_action, "previous_action")
    visits = _array(visit_counts, (size, size), "visit_counts")
    if np.any(visits < 0):
        raise ValueError("visit_counts must be nonnegative")
    if mode not in MODES:
        raise ValueError(f"unknown navigation mode: {mode!r}")
    scale = float(size - 1)
    summary = np.concatenate((state[:3], state[4:11])).copy()
    summary[:2] /= scale
    summary[3:7] /= np.array([size * size, scale, scale, 2 * scale], np.float32)
    summary[7:10] /= np.array([size * size, scale, scale], np.float32)
    stage = np.eye(4, dtype=np.float32)[int(state[3])]
    mode_code = np.eye(len(MODES), dtype=np.float32)[MODES.index(mode)]
    encoded = np.concatenate((state[11:], (visits / (1.0 + visits)).reshape(-1),
                              summary, stage, goal / scale, start / scale,
                              (goal - state[:2]) / scale, (start - state[:2]) / scale,
                              mode_code, previous_action)).astype(np.float32)
    if not np.all(np.isfinite(encoded)):
        raise ValueError("encoded observation is not finite")
    return encoded


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean")
    return bool(value)


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read JSON {path}: {exc}") from exc


def _resolve(base, value):
    if not isinstance(value, str) or not value:
        raise ValueError("episode paths must be nonempty strings")
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def _visit(visits, pos):
    x, y = np.rint(pos).astype(int)
    visits[y, x] += 1.0


def load_dataset(manifest_path):
    """Load validated float32 arrays and provenance, rejecting dataset leakage.

    The returned ``meta`` is JSON-serializable. Integer ``splits`` use train=0,
    validation=1 and test=2. No samples are shuffled or statistically normalized
    here, so later fitting of normalizers must use training rows only.
    """
    manifest_path = Path(manifest_path).resolve()
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != 1:
        raise ValueError("manifest schema_version must be 1")
    size = _size(manifest.get("size"))
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("manifest episodes must be a nonempty list")
    seed_splits = {}
    for entry in episodes:
        if not isinstance(entry, dict):
            raise ValueError("each manifest episode must be an object")
        seed = _integer(entry.get("seed"), "manifest seed")
        split = entry.get("split")
        if split not in SPLITS:
            raise ValueError(f"invalid manifest split: {split!r}")
        if seed in seed_splits and seed_splits[seed] != split:
            raise ValueError(f"map split leakage: seed {seed} appears in different splits")
        seed_splits[seed] = split
    for seed, split in seed_splits.items():
        if split_for_seed(seed) != split:
            raise ValueError(f"seed {seed}: split must match split_for_seed ({split_for_seed(seed)})")

    names = ("observations", "next_observations", "actions", "rewards", "terminals",
             "timeouts", "truncated", "splits", "map_seeds", "stages", "episode_indices", "timesteps")
    columns = {name: [] for name in names}
    seen_paths, seen_ids, seen_content = set(), set(), {}
    provenance, rejected_total, rows_total = [], 0, 0
    for episode_index, entry in enumerate(episodes):
        path = _resolve(manifest_path.parent, entry.get("path"))
        metadata_path = (_resolve(manifest_path.parent, entry["metadata_path"])
                         if "metadata_path" in entry else path.with_suffix(".metadata.json"))
        if path in seen_paths:
            raise ValueError(f"duplicate episode path: {path}")
        seen_paths.add(path)
        metadata = _read_json(metadata_path)
        if metadata.get("schema_version") != 2:
            raise ValueError(f"{path.name}: recorded dataset schema_version must be 2")
        episode_id = metadata.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError(f"{path.name}: missing episode_id")
        if episode_id in seen_ids:
            raise ValueError(f"duplicate episode_id: {episode_id}")
        seen_ids.add(episode_id)
        seed = entry["seed"]
        policy, split = entry.get("policy"), entry["split"]
        if not isinstance(policy, str) or not policy:
            raise ValueError("manifest policy must be nonempty")
        for key, expected in (("map_seed", seed), ("behavior_policy", policy), ("split", split)):
            if metadata.get(key) != expected:
                raise ValueError(f"{path.name}: metadata {key} disagrees with manifest")
        config = metadata.get("config", {})
        if config.get("size") != size:
            raise ValueError(f"{path.name}: metadata map size disagrees with manifest")
        goal = _point(config.get("goal"), size, "metadata goal")
        start = _point(config.get("start"), size, "metadata start")
        status = metadata.get("status")
        if not isinstance(status, str) or status in ("", "recording"):
            raise ValueError(f"{path.name}: episode has not been finalized")
        terminal = _flag(metadata.get("terminal"), "metadata terminal")
        timeout = _flag(metadata.get("timeout"), "metadata timeout")
        truncated = _flag(metadata.get("truncated"), "metadata truncated")
        expected_timeout = status in ("step_limit", "return_step_limit")
        expected_interrupted = status in ("window_closed", "cancelled")
        if (timeout != expected_timeout or truncated != (expected_timeout or expected_interrupted)
                or terminal != (not expected_timeout and not expected_interrupted)):
            raise ValueError(f"{path.name}: status and terminal/timeout/truncated metadata disagree")
        blob = path.read_bytes()
        rows = pickle.loads(blob)  # Trusted, project-generated files only.
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path.name}: expected a nonempty list of transitions")
        if metadata.get("transitions") != len(rows):
            raise ValueError(f"{path.name}: metadata transition count mismatch")
        visits = np.zeros((size, size), dtype=np.float32)
        previous_action = np.zeros(2, dtype=np.float32)
        previous_next = None
        content = hashlib.sha256()
        content.update(np.int64(size).tobytes())
        rejected_episode = 0
        for timestep, row in enumerate(rows):
            prefix = f"{path.name} transition {timestep}"
            if not isinstance(row, dict):
                raise ValueError(f"{prefix}: expected transition object")
            for key, expected in (("episode_id", episode_id), ("map_seed", seed),
                                  ("behavior_policy", policy), ("split", split), ("timestep", timestep)):
                if row.get(key) != expected:
                    raise ValueError(f"{prefix}: {key} metadata mismatch")
            state = _state(row.get("state"), size, f"{prefix}.state")
            next_state = _state(row.get("next_state"), size, f"{prefix}.next_state")
            action = _action(row.get("action"), f"{prefix}.action")
            reward = float(row.get("reward", float("nan")))
            if not np.isfinite(reward):
                raise ValueError(f"{prefix}: reward must be finite")
            if row.get("stage") != int(state[3]):
                raise ValueError(f"{prefix}: stage is not the action-time state stage")
            if not np.allclose(action, next_state[:2] - state[:2], atol=1e-5, rtol=0):
                raise ValueError(f"{prefix}: action does not match executed position delta")
            if previous_next is not None and not np.allclose(previous_next, state, atol=1e-5, rtol=0):
                raise ValueError(f"{prefix}: next_state/state continuity is broken")
            mode, next_mode = row.get("mode"), row.get("next_mode")
            if mode not in MODES or next_mode not in MODES:
                raise ValueError(f"{prefix}: mode and next_mode are required")
            # A controller can switch mode during planning before the next
            # action. next_mode describes the immediate post-observation state;
            # it need not equal the following action-time mode.
            flags = [_flag(row.get(key), f"{prefix}.{key}") for key in ("terminal", "timeout", "truncated")]
            if flags != ([terminal, timeout, truncated] if timestep == len(rows)-1 else [False, False, False]):
                raise ValueError(f"{prefix}: terminal/timeout/truncated flags inconsistent with episode ending")
            rejected = _flag(row.get("motion_rejected", False), f"{prefix}.motion_rejected")
            if timestep == 0:
                if not np.allclose(state[:2], start, atol=1e-5, rtol=0):
                    raise ValueError(f"{prefix}: first position disagrees with episode start")
                _visit(visits, state[:2])
            observation = encode_observation(state, size, goal, start, mode, previous_action, visits)
            if not rejected and np.linalg.norm(action) > 1e-6:
                _visit(visits, next_state[:2])
            next_observation = encode_observation(next_state, size, goal, start, next_mode, action, visits)
            # Physical trajectory identity ignores labels which can change
            # between code versions; relabeled copies are still duplicates.
            for value in (state[:2], state[11:], action, next_state[:2], next_state[11:]):
                content.update(np.asarray(value, dtype="<f4").tobytes())
            content.update(np.float64(reward).tobytes())
            if rejected:
                rejected_episode += 1
            else:
                values = (observation, next_observation, action.copy(), reward, flags[0], flags[1], flags[2],
                          SPLITS[split], seed, int(state[3]), episode_index, timestep)
                for name, value in zip(names, values):
                    columns[name].append(value)
            previous_next, previous_action = next_state, action.copy()
        digest = content.hexdigest()
        if digest in seen_content:
            raise ValueError(f"duplicate trajectory content: {path} and {seen_content[digest]}")
        seen_content[digest] = str(path)
        rows_total += len(rows)
        rejected_total += rejected_episode
        provenance.append(dict(path=str(path), metadata_path=str(metadata_path), episode_id=episode_id,
            seed=seed, policy=policy, split=split, status=status, rows=len(rows),
            retained_rows=len(rows)-rejected_episode, rejected_motion_rows=rejected_episode,
            sha256=hashlib.sha256(blob).hexdigest(), trajectory_sha256=digest,
            metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            goal=goal.tolist(), start=start.tolist(), collector_config=config))
    if not columns["actions"]:
        raise ValueError("dataset contains no usable transitions after rejecting ambiguous motion rows")
    arrays = {}
    for name, values in columns.items():
        dtype = (np.float32 if name in ("observations", "next_observations", "actions", "rewards")
                 else np.bool_ if name in ("terminals", "timeouts", "truncated") else np.int64)
        arrays[name] = np.asarray(values, dtype=dtype)
    specification = context_spec(size)
    arrays["meta"] = dict(schema_version=1, source_schema_version=2,
        feature_dim=specification["feature_dim"], size=size, context_spec=specification,
        manifest_path=str(manifest_path), manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        episodes=provenance, episode_count=len(provenance), records_seen=rows_total,
        samples_loaded=len(columns["actions"]), rejected_motion_dropped=rejected_total,
        split_counts={name: int(np.count_nonzero(arrays["splits"] == code)) for name, code in SPLITS.items()},
        stage_counts={str(stage): int(np.count_nonzero(arrays["stages"] == stage)) for stage in range(4)},
        policy_episode_counts=dict(Counter(p["policy"] for p in provenance)))
    return arrays
