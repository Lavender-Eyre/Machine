import numpy as np


class RaySensor:
    """Local sensor; dynamic changes are detected by comparing scans."""
    def __init__(self, env, range=12, num_rays=32):
        self.env = env
        self.range = int(range)
        self.num_rays = int(num_rays)
        angles = np.linspace(0, 2*np.pi, self.num_rays, endpoint=False)
        self.directions = [(float(np.cos(a)), float(np.sin(a))) for a in angles]
        # Interleave real rays only on demand. Planner predictions retain the
        # normal geometry; offline evaluation can use detail_directions to
        # match the sensor capability enabled by the experiment.
        offset = np.pi/self.num_rays if self.num_rays else 0.
        self._detail_directions = [(float(np.cos(a+offset)), float(np.sin(a+offset)))
                                   for a in angles]
        self.previous = {}
        self.changed_cells = set()
        self.last_ray_count = 0
        self.last_extra_cells = set()

    @property
    def detail_directions(self):
        """Full optional scan geometry for an equally capable offline baseline."""
        return tuple(self.directions) + tuple(self._detail_directions)

    def scan(self, pos, detail=False):
        pos = np.asarray(pos, dtype=float)
        x, y = np.rint(pos).astype(int)
        observations = [(int(x), int(y), 0)]
        self.last_ray_count = len(self.directions)
        self.last_extra_cells = set()
        for direction in self.directions:
            observations.extend(self.env.raycast(pos, direction, self.range))
        if detail:
            base_cells = {(int(x), int(y)) for x, y, _ in observations}
            extra_observations = []
            for direction in self._detail_directions:
                extra_observations.extend(self.env.raycast(pos, direction, self.range))
            self.last_ray_count += len(self._detail_directions)
            self.last_extra_cells = {(int(x), int(y)) for x, y, _ in extra_observations} - base_cells
            observations.extend(extra_observations)
        merged = {}
        for x, y, value in observations:
            key = (int(x), int(y))
            merged[key] = max(merged.get(key, 0), int(value))
        current = dict(merged)
        self.changed_cells = {cell for cell, value in current.items()
                              if cell in self.previous and
                              self.previous[cell] != value}
        self.previous = current
        return [(x, y, value) for (x, y), value in current.items()]
