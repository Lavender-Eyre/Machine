"""Backward-compatible transitions with reproducible episode metadata."""
import hashlib
import json
from pathlib import Path
import pickle
from uuid import uuid4

import numpy as np


def split_for_seed(seed):
    """Whole maps belong to one split; adjacent steps never cross splits."""
    if seed is None:
        return 'unspecified'
    bucket = int(hashlib.sha256(str(int(seed)).encode('ascii')).hexdigest()[:8], 16) % 10
    return 'train' if bucket < 7 else 'validation' if bucket < 8 else 'test'


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Not JSON serializable: {type(value).__name__}')


class OfflineDataset:
    def __init__(self, map_seed=None, behavior_policy='unspecified', config=None):
        self.data = []
        self.metrics = {}
        self.metadata = dict(schema_version=2, episode_id=uuid4().hex,
                             map_seed=map_seed, behavior_policy=behavior_policy,
                             split=split_for_seed(map_seed), config=dict(config or {}),
                             status='recording')

    def add(self, state, action, reward, next_state, stage, **extra):
        record = dict(state=np.array(state, copy=True), action=np.array(action, copy=True),
                      reward=float(reward), next_state=np.array(next_state, copy=True),
                      stage=int(stage), episode_id=self.metadata['episode_id'],
                      map_seed=self.metadata['map_seed'], timestep=len(self.data),
                      behavior_policy=self.metadata['behavior_policy'],
                      split=self.metadata['split'], terminal=False, timeout=False,
                      truncated=False, failure_reason=None)
        record.update(extra)
        self.data.append(record)

    def finalize(self, status, failure_reason=None, failure_penalty=0.):
        """Distinguish task termination from budget truncation or interruption."""
        if self.metadata['status'] != 'recording':
            return
        timeout = status in ('step_limit', 'return_step_limit')
        interrupted = status in ('window_closed', 'cancelled')
        terminal = not timeout and not interrupted
        self.metadata.update(status=status, failure_reason=failure_reason,
                             terminal=terminal, timeout=timeout,
                             truncated=timeout or interrupted, transitions=len(self.data))
        if self.data:
            self.data[-1].update(terminal=terminal, timeout=timeout,
                                 truncated=timeout or interrupted, failure_reason=failure_reason)
            self.data[-1]['reward'] += float(failure_penalty)
            self.data[-1]['episode_end_penalty'] = float(failure_penalty)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Existing consumers still receive a list of transition dictionaries.
        with path.open('wb') as stream:
            pickle.dump(self.data, stream, protocol=pickle.HIGHEST_PROTOCOL)
        sidecar = self.save_metadata(path)
        print(f'saved: {len(self.data)} transitions; metadata: {sidecar}')

    def save_metadata(self, path):
        """Refresh post-run metrics without rewriting the large trajectory."""
        path = Path(path)
        sidecar = path.with_suffix('.metadata.json')
        sidecar.write_text(json.dumps({**self.metadata, 'metrics': self.metrics},
                                     indent=2, ensure_ascii=False, default=_json_default), encoding='utf-8')
        return sidecar
