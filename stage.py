"""Interpretable online exploration labels; never a navigation mode controller."""
from collections import deque

import numpy as np


class StageDetector:
    def __init__(self, window=30, hysteresis=3, warmup_steps=3,
                 low_information_gain=8.0, low_new_cells=1.0,
                 low_topology_changes=0, stable_junction_steps=3):
        if int(window) < 2 or int(hysteresis) < 1:
            raise ValueError('window >= 2 and hysteresis >= 1 are required')
        self.window, self.hysteresis = int(window), int(hysteresis)
        self.warmup_steps = max(1, int(warmup_steps))
        self.low_information_gain = float(low_information_gain)
        self.low_new_cells = float(low_new_cells)
        self.low_topology_changes = int(low_topology_changes)
        self.stable_junction_steps = max(1, int(stable_junction_steps))
        self.stage = 0
        self.last_coverage, self.last_nodes = 0.0, 0
        self.last_distance = None  # Compatibility; deliberately never populated.
        self.stable_steps = 0
        self.history = deque(maxlen=self.window)
        self.transitions = []
        self.diagnostics = {}
        self._samples = 0
        self._last_timestep = None
        self._topology_total = None
        self._topology_revision = None
        self._stable_junctions = 0

    def update(self, robot_pos, nodes, coverage, goal=None, *, timestep=None,
               new_cells=None, frontier_count=None, best_information_gain=None,
               topology_snapshot=None, exploration_finished=False, navigating=False):
        """Label one observation using only online evidence.

        ``goal`` and ``robot_pos`` are compatibility inputs, not stage criteria.
        Use the same timestep for repeated reads of one observation so windows
        advance once. ``exploration_finished`` certifies no useful reachable
        viewpoint after an independent audit; it never bypasses the stability
        window. Navigation never waits for this label; ``navigating`` is only
        diagnostic. Without new_cells and topology data Stage 3 is conservative.
        """
        if timestep is not None and timestep == self._last_timestep:
            return self.stage
        if timestep is not None and self._last_timestep is not None and timestep < self._last_timestep:
            raise ValueError('timestep must be nondecreasing within an episode')
        coverage = float(coverage)
        node_count = len(nodes)
        coverage_gain = max(0.0, coverage-self.last_coverage)
        information_known = new_cells is not None
        information = max(0.0, float(new_cells)) if information_known else coverage_gain
        topology = topology_snapshot or {}
        revision = topology.get('revision')
        total = topology.get('total_changes')
        if total is not None:
            changes = max(0, int(total)-(self._topology_total or 0))
            self._topology_total = int(total)
        elif revision is not None:
            changes = int(topology.get('change_count', 0)) if revision != self._topology_revision else 0
        else:
            changes = abs(node_count-self.last_nodes)
        self._topology_revision = revision
        junctions = int(topology.get('junction_count', 0))
        if junctions and changes <= self.low_topology_changes:
            self._stable_junctions += 1
        else:
            self._stable_junctions = 0
        self.history.append({'new_cells': information, 'information_known': information_known,
                             'topology_known': bool(topology_snapshot is not None),
                             'coverage': coverage, 'changes': changes,
                             'frontiers': frontier_count, 'gain': best_information_gain})
        self._samples += 1
        full_window = len(self.history) == self.window
        growth = float(np.mean([p['new_cells'] for p in self.history]))
        window_changes = sum(p['changes'] for p in self.history)
        gain_known = best_information_gain is not None
        gain = float(best_information_gain) if gain_known else None
        no_valuable_frontier = bool(exploration_finished or frontier_count == 0 or
                                    (gain_known and gain <= self.low_information_gain))
        if gain_known and gain > self.low_information_gain:
            no_valuable_frontier = False
        window_stable = (full_window and all(p['information_known'] for p in self.history)
                         and all(p['topology_known'] for p in self.history)
                         and growth <= self.low_new_cells
                         and window_changes <= self.low_topology_changes)
        if window_stable and no_valuable_frontier:
            self.stable_steps += 1
        else:
            self.stable_steps = 0
        previous = self.stage
        reason = None
        if self._samples <= self.warmup_steps:
            self.stage = 0
        elif self.stage == 3:
            if changes > self.low_topology_changes or information > self.low_new_cells or (
                    gain_known and gain > self.low_information_gain*1.5):
                self.stage = 2 if junctions else 1
                self.stable_steps = 0
                reason = 'new_online_structure_or_information'
        elif self.stable_steps >= self.hysteresis:
            self.stage = 3
            reason = 'stable_information_and_topology_no_valuable_frontier'
        elif self._stable_junctions >= self.stable_junction_steps:
            self.stage = 2
            reason = 'persistent_connection_structure'
        elif self.stage == 0:
            self.stage = 1
            reason = 'initial_scan_complete_expanding_map'
        self.diagnostics = {
            'window_samples': len(self.history), 'window_size': self.window,
            'mean_new_cells': growth, 'window_topology_changes': window_changes,
            'coverage_growth': coverage-self.history[0]['coverage'],
            'frontier_change': (int(frontier_count-self.history[0]['frontiers'])
                                if frontier_count is not None and self.history[0]['frontiers'] is not None
                                else None),
            'stable_junction_steps': self._stable_junctions,
            'low_gain_stable_steps': self.stable_steps,
            'no_valuable_frontier': no_valuable_frontier,
            'navigating': bool(navigating), 'reason': reason,
        }
        if self.stage != previous:
            self.transitions.append({'timestep': self._samples-1 if timestep is None else int(timestep),
                                     'from': previous, 'to': self.stage, 'reason': reason})
        self.last_coverage, self.last_nodes = coverage, node_count
        self._last_timestep = timestep
        return self.stage
