import numpy as np


class OccupancyGrid:
    """Time-aware belief map with a compatibility ``grid`` view.

    ``grid`` remains -1/0/1 for Frontier and A*.  Dynamic state and confidence
    are stored separately so existing planners never mistake metadata for a
    traversable cell.
    """
    UNKNOWN, FREE, STATIC, DYNAMIC, RISK = -1, 0, 1, 2, 3

    def __init__(self, size, confidence_decay=0.995):
        shape = (int(size), int(size))
        self.grid = np.full(shape, -1, dtype=np.int8)
        self.state = np.zeros(shape, dtype=np.int8)
        self.confidence = np.zeros(shape, dtype=np.float32)
        # Visualization metadata only: count scans, not overlapping ray hits.
        self.observation_count = np.zeros(shape, dtype=np.uint32)
        self.last_seen = np.full(shape, -1, dtype=np.int64)
        self.change_score = np.zeros(shape, dtype=np.float32)
        self.time = 0
        self.version = 0
        self.confidence_decay = float(confidence_decay)
        self.changed_cells = set()

    def update(self, scan, changed_cells=None):
        self.time += 1
        seen = set()
        self.confidence *= self.confidence_decay
        self.changed_cells = set()
        external_changes = set(changed_cells or ())
        for x, y, value in scan:
            x, y, value = int(x), int(y), int(value)
            if not (0 <= y < self.grid.shape[0] and 0 <= x < self.grid.shape[1]):
                continue
            if (x, y) not in seen:
                if self.observation_count[y, x] < np.iinfo(np.uint32).max:
                    self.observation_count[y, x] += 1
                seen.add((x, y))
            old = int(self.grid[y, x])
            if old != -1 and old != value:
                self.change_score[y, x] = min(1.0, self.change_score[y, x] + 0.35)
                self.changed_cells.add((x, y))
            if (x, y) in external_changes:
                self.change_score[y, x] = min(1.0, self.change_score[y, x] + 0.25)
                self.changed_cells.add((x, y))
            self.grid[y, x] = value
            self.state[y, x] = self.DYNAMIC if self.change_score[y, x] >= 0.35 else (
                self.FREE if value == 0 else self.STATIC)
            self.confidence[y, x] = min(1.0, self.confidence[y, x] + 0.35)
            self.last_seen[y, x] = self.time
        # Changes decay only after repeated consistent observations.
        self.change_score *= 0.995
        self.version += 1 if seen else 0
        return self.changed_cells

    @property
    def dynamic_mask(self):
        # A recently changed cell can be FREE now. History must not keep an
        # opened door blocked after a fresh laser observation clears it.
        return (self.state == self.DYNAMIC) & (self.grid == 1)

    @property
    def stale_mask(self):
        return (self.last_seen >= 0) & ((self.time - self.last_seen) > 25)
