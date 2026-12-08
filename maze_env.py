"""Unknown static maze with dense room partitions and winding passages.

The robot only receives local raycasts.  ``dynamic_obstacles`` is kept inside
the environment and is never exposed to the planner or mapping module.
"""
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


class Maze2D:
    def __init__(self, size=80, dynamic=False, num_dynamic=0,
                 dynamic_period=1, dynamic_turn_interval=30,
                 dynamic_radius_min=1.0, dynamic_radius_max=2.0,
                 dynamic_radius_period=120, dynamic_walls=False,
                 num_dynamic_walls=18, wall_period=40, wall_max_length=11,
                 goal_min_distance=None):
        if not (0 < dynamic_radius_min <= dynamic_radius_max and
                dynamic_radius_period > 0):
            raise ValueError('Require 0 < radius_min <= radius_max and period > 0')
        self.dynamic_radius_min = float(dynamic_radius_min)
        self.dynamic_radius_max = float(dynamic_radius_max)
        self.dynamic_radius_period = float(dynamic_radius_period)
        self.size = int(size)
        if self.size < 20:
            raise ValueError('Maze size must be at least 20')
        self.map = np.ones((self.size, self.size), dtype=np.uint8)
        self.generate_map()
        self.start = self.random_free()
        self.goal = self.sample_distant_goal(goal_min_distance)
        self.path_history = []
        self.time = 0
        self.dynamic_enabled = bool(dynamic)
        self.dynamic_period = max(1, int(dynamic_period))
        self.dynamic_turn_interval = max(1, int(dynamic_turn_interval))
        self.dynamic_obstacles = []
        if int(wall_period) < 2 or int(num_dynamic_walls) < 0 or int(wall_max_length) < 3:
            raise ValueError('Require wall_period >= 2, wall count >= 0, wall_max_length >= 3')
        self.wall_period = int(wall_period)
        self.wall_max_length = int(wall_max_length)
        self.dynamic_walls = []
        if self.dynamic_enabled:
            self._spawn_dynamic_obstacles(int(num_dynamic))
            if dynamic_walls:
                self._spawn_dynamic_walls(int(num_dynamic_walls))

    def _spawn_dynamic_walls(self, count):
        """Environment-only gates: removable wall sections or corridor shutters.

        Select wall panels with free space on both sides.  Never
        change the outer boundary or put a gate on the start/goal positions.
        """
        candidates = {0: [], 1: []}
        for y in range(2, self.size-2):
            for x in range(2, self.size-2):
                for dx, dy in ((1, 0), (0, 1)):
                    for thickness in (1, 2):
                        for length in range(3, self.wall_max_length+1, 2):
                            axis = np.array([dx, dy])
                            normal = np.array([-dy, dx])
                            origin = np.array([x, y])
                            strip = origin + np.arange(length)[:, None]*axis
                            cells = (strip[:, None, :] + np.arange(thickness)[None, :, None]*normal).reshape(-1, 2)
                            before, after = strip-normal, strip+thickness*normal
                            ends = (origin+np.array([-1, length])[:, None]*axis)[:, None, :] + np.arange(thickness)[None, :, None]*normal
                            ends = ends.reshape(-1, 2)
                            bounds = np.concatenate((cells, before, after, ends))
                            if np.any(bounds < 1) or np.any(bounds >= self.size-1):
                                continue
                            values = self.map[cells[:, 1], cells[:, 0]]
                            if not np.all(values == values[0]):
                                continue
                            if not (np.all(self.map[before[:, 1], before[:, 0]] == 0) and
                                    np.all(self.map[after[:, 1], after[:, 0]] == 0)):
                                continue
                            initial = int(values[0])
                            # Temporary panels extend from existing walls.
                            if initial == 0 and not np.any(self.map[ends[:, 1], ends[:, 0]] == 1):
                                continue
                            if any(np.min(np.linalg.norm(cells-p, axis=1)) < 3
                                   for p in (self.start, self.goal)):
                                continue
                            candidates[initial].append(cells)
        for pool in candidates.values():
            np.random.shuffle(pool)
            pool.sort(key=len)  # pop longest first, random among equal lengths
        for i in range(count):
            selected = None
            for initial in (1-i%2, i%2):
                while candidates[initial]:
                    cells = candidates[initial].pop()
                    if all(np.min(np.linalg.norm(cells[:, None, :]-w['cells'][None, :, :],
                                                 axis=2)) >= 2
                           for w in self.dynamic_walls):
                        selected = (initial, cells)
                        break
                if selected is not None:
                    break
            if selected is None:
                break  # Some mazes contain fewer suitable wall sections.
            initial, cells = selected
            self.dynamic_walls.append(dict(cells=cells, initial=initial,
                                           closed=bool(initial),
                                           delay=i*max(1, self.wall_period//(2*max(1, count)))))

    def _update_dynamic_walls(self, robot_pos=None):
        for wall in self.dynamic_walls:
            cells = wall['cells']
            tick = max(0, self.time-wall['delay'])
            closed = bool(wall['initial']) ^ bool((tick % self.wall_period) >= self.wall_period//2)
            if closed == wall['closed']:
                continue
            if closed:
                # Physical environment protection, not knowledge available to
                # the planner: postpone closure while an actor occupies it.
                actors = [(o['pos'], o['radius']) for o in self.dynamic_obstacles]
                if robot_pos is not None:
                    actors.append((np.asarray(robot_pos, float), 0.5))
                if any(np.min(np.linalg.norm(np.maximum(np.abs(cells-p)-0.5, 0), axis=1))
                       <= radius for p, radius in actors):
                    continue
            self.map[cells[:, 1], cells[:, 0]] = int(closed)
            wall['closed'] = closed

    def generate_map(self):
        # Subdivide the usable area instead of repeatedly overlapping rooms,
        # which used to erase internal walls and produce large empty spaces.
        self.map[:] = 1
        self.map[2:-2, 2:-2] = 0
        rooms = []
        minimum, thickness, doorway = 10, 2, 3

        def divide(x0, y0, x1, y1):
            width, height = x1-x0, y1-y0
            can_x, can_y = width >= 2*minimum+thickness, height >= 2*minimum+thickness
            if not can_x and not can_y:
                rooms.append((x0, y0, x1, y1))
                return
            vertical = can_x and (not can_y or width > 1.3*height or
                                  (height <= 1.3*width and np.random.rand() < 0.5))
            if vertical:
                split = np.random.randint(x0+minimum, x1-minimum-thickness+1)
                self.map[y0:y1, split:split+thickness] = 1
                door = np.random.randint(y0+2, y1-doorway-1)
                self.map[door:door+doorway, split:split+thickness] = 0
                if height >= 20 and np.random.rand() < 0.4:
                    second = y1-doorway-2 if door < (y0+y1)/2 else y0+2
                    self.map[second:second+doorway, split:split+thickness] = 0
                divide(x0, y0, split, y1)
                divide(split+thickness, y0, x1, y1)
            else:
                split = np.random.randint(y0+minimum, y1-minimum-thickness+1)
                self.map[split:split+thickness, x0:x1] = 1
                door = np.random.randint(x0+2, x1-doorway-1)
                self.map[split:split+thickness, door:door+doorway] = 0
                if width >= 20 and np.random.rand() < 0.4:
                    second = x1-doorway-2 if door < (x0+x1)/2 else x0+2
                    self.map[split:split+thickness, second:second+doorway] = 0
                divide(x0, y0, x1, split)
                divide(x0, split+thickness, x1, y1)

        divide(2, 2, self.size-2, self.size-2)
        # Child walls can meet earlier doorways: join disconnected rooms by
        # opening the smallest number of wall cells, only inside the boundary.
        self._connect_free_regions()
        self.partition_count = 0
        for x0, y0, x1, y1 in rooms:
            # L partitions leave a three-cell passage around their endpoints.
            cx, cy = (x0+x1)//2, (y0+y1)//2
            trial = self.map.copy()
            if np.random.rand() < 0.5:
                trial[y0+3:y1-3, cx:cx+2] = 1
                trial[cy:cy+2, cx:x1-3] = 1
            else:
                trial[cy:cy+2, x0+3:x1-3] = 1
                trial[cy:y1-3, cx:cx+2] = 1
            if self._free_connected(trial):
                self.map[:] = trial
                self.partition_count += 1

    @staticmethod
    def _reachable(grid):
        cells = np.argwhere(grid == 0)
        seen = np.zeros_like(grid, dtype=bool)
        if not len(cells):
            return seen
        y, x = cells[0]
        seen[y, x] = True
        queue = deque([(int(x), int(y))])
        h, w = grid.shape
        while queue:
            x, y = queue.popleft()
            for nx, ny in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] == 0 and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((nx, ny))
        return seen

    @classmethod
    def _free_connected(cls, grid):
        return int(cls._reachable(grid).sum()) == int(np.sum(grid == 0))

    def _connect_free_regions(self):
        # Environment generation only; this ground-truth search is never used
        # by the robot.  0-1 BFS minimizes removed wall cells for each repair.
        while True:
            reached = self._reachable(self.map)
            if np.all(reached[self.map == 0]):
                return
            queue = deque((int(x), int(y)) for y, x in np.argwhere(reached))
            cost = np.full(self.map.shape, np.inf)
            cost[reached] = 0
            parents, end = {}, None
            while queue:
                x, y = queue.popleft()
                if self.map[y, x] == 0 and not reached[y, x]:
                    end = (x, y)
                    break
                for nx, ny in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                    if not (2 <= nx < self.size-2 and 2 <= ny < self.size-2):
                        continue
                    weight = int(self.map[ny, nx])
                    value = cost[y, x]+weight
                    if value < cost[ny, nx]:
                        cost[ny, nx] = value
                        parents[(nx, ny)] = (x, y)
                        (queue.append if weight else queue.appendleft)((nx, ny))
            if end is None:
                raise RuntimeError('Could not connect generated rooms')
            while end in parents:
                x, y = end
                # Widen repaired doorways to keep room for observation poses.
                self.map[max(2,y-1):min(self.size-2,y+2),
                         max(2,x-1):min(self.size-2,x+2)] = 0
                end = parents[end]

    def random_free(self):
        free = np.argwhere(self.map == 0)
        y, x = free[np.random.randint(len(free))]
        return np.array([x, y], dtype=float)

    def sample_distant_goal(self, minimum=None):
        """Environment setup only: sample a distant, connected task endpoint.

        Use exact four-connected path distance rather than distance through
        walls. The map and distance field are never supplied to the robot.
        On small maps use the farthest reachable band instead of retry loops.
        """
        minimum = 0.8*self.size if minimum is None else float(minimum)
        if not np.isfinite(minimum) or minimum < 0:
            raise ValueError('goal_min_distance must be finite and nonnegative')
        sx, sy = np.rint(self.start).astype(int)
        distance = np.full(self.map.shape, -1, dtype=int)
        distance[sy, sx] = 0
        queue = deque([(int(sx), int(sy))])
        while queue:
            x, y = queue.popleft()
            for nx, ny in ((x+1,y), (x-1,y), (x,y+1), (x,y-1)):
                if (0 <= nx < self.size and 0 <= ny < self.size and
                        self.map[ny, nx] == 0 and distance[ny, nx] < 0):
                    distance[ny, nx] = distance[y, x]+1
                    queue.append((nx, ny))
        farthest = int(distance.max())
        if farthest < 1:
            raise ValueError('No distinct reachable goal')
        cutoff = min(farthest, max(minimum, 0.8*farthest))
        candidates = np.argwhere(distance >= cutoff)[:, ::-1]
        euclidean = np.linalg.norm(candidates-self.start, axis=1)
        spatially_far = euclidean >= min(0.5*self.size, 0.8*euclidean.max())
        candidates = candidates[spatially_far]
        goal = candidates[np.random.randint(len(candidates))]
        self.goal_path_distance = int(distance[goal[1], goal[0]])
        return goal.astype(float)

    def _spawn_dynamic_obstacles(self, count):
        free = np.argwhere(self.map == 0)
        for _ in range(count):
            for idx in np.random.permutation(len(free)):
                y, x = free[idx]
                pos = np.array([float(x), float(y)])
                radius = self.dynamic_radius_min
                if (self._wall_clearance(pos) > radius + 0.01 and
                        np.linalg.norm(pos-self.start) > radius+0.5 and
                        np.linalg.norm(pos-self.goal) > radius+0.5 and
                        all(np.linalg.norm(pos-o['pos']) > radius+o['radius']
                            for o in self.dynamic_obstacles)):
                    break
            else:
                raise ValueError('Not enough free space for requested obstacle radii')
            angle = np.random.uniform(0, 2*np.pi)
            self.dynamic_obstacles.append({
                'pos': np.array([float(x), float(y)]),
                'velocity': 0.45*np.array([np.cos(angle), np.sin(angle)]),
                'radius': radius,
                'radius_phase': np.random.uniform(0, 2*np.pi),
                'motion_steps': 0,
                'visits': {},
            })

    def _wall_clearance(self, point):
        """Distance to solid cell squares, not just their center points."""
        p = np.asarray(point, dtype=float)
        limit = self.dynamic_radius_max + 1.0
        x0, y0 = np.maximum(0, np.floor(p-limit).astype(int))
        x1, y1 = np.minimum(self.size-1, np.ceil(p+limit).astype(int))
        walls = np.argwhere(self.map[y0:y1+1, x0:x1+1] == 1)
        clearance = min(p[0]+0.5, p[1]+0.5,
                        self.size-0.5-p[0], self.size-0.5-p[1], limit)
        if len(walls):
            centers = walls[:, ::-1] + np.array([x0, y0])
            offsets = np.maximum(np.abs(centers-p)-0.5, 0)
            clearance = min(clearance, float(np.min(np.linalg.norm(offsets, axis=1))))
        return clearance

    def _update_radius(self, obstacle):
        phase = 2*np.pi*self.time/self.dynamic_radius_period + obstacle['radius_phase']
        desired = self.dynamic_radius_min + (self.dynamic_radius_max-self.dynamic_radius_min)*(
            0.5+0.5*np.sin(phase))
        # Narrow passages limit expansion; never grow into a wall.
        obstacle['radius'] = min(desired, max(0.0, self._wall_clearance(obstacle['pos'])-0.01))

    def is_dynamic_occupied(self, point):
        p = np.asarray(point, dtype=float)
        return any(np.linalg.norm(p-o['pos']) <= o['radius']
                   for o in self.dynamic_obstacles)

    def is_occupied(self, point):
        x, y = np.rint(point).astype(int)
        return (x < 0 or y < 0 or x >= self.size or y >= self.size or
                self.map[y, x] == 1 or self.is_dynamic_occupied((x, y)))

    def update_dynamic(self, robot_pos=None):
        if self.dynamic_enabled:
            self._update_dynamic_walls(robot_pos)
        if not self.dynamic_enabled or self.time % self.dynamic_period:
            self.time += 1
            return
        for obstacle in self.dynamic_obstacles:
            self._update_radius(obstacle)
            old = obstacle['pos'].copy()
            cell = tuple(np.rint(old).astype(int))
            visits = obstacle.setdefault('visits', {})
            visits[cell] = visits.get(cell, 0) + 1
            steps = obstacle.get('motion_steps', 0)
            velocity = obstacle['velocity']
            radius = obstacle['radius']
            if (steps % self.dynamic_turn_interval == 0 or np.linalg.norm(velocity) < 1e-8 or
                    not self._dynamic_segment_free(old, old+velocity, radius)):
                # Choose a direction with space ahead and little previous
                # traffic, rather than reversing along the same short line.
                speed = float(np.linalg.norm(velocity)) or 0.45
                best_score, best_velocity = -np.inf, np.zeros(2)
                for angle in np.random.uniform(0, 2*np.pi) + np.arange(24)*2*np.pi/24:
                    trial = speed*np.array([np.cos(angle), np.sin(angle)])
                    score, previous = 0.0, old
                    for k in range(1, 17):
                        ahead = old+k*trial
                        if not self._dynamic_segment_free(previous, ahead, radius):
                            break
                        key = tuple(np.rint(ahead).astype(int))
                        score += 1.0/(1.0+visits.get(key, 0))
                        previous = ahead
                    if score > best_score and self._dynamic_segment_free(old, old+trial, radius):
                        best_score, best_velocity = score, trial
                obstacle['velocity'] = best_velocity
            new = old + obstacle['velocity']
            if self._dynamic_segment_free(old, new, radius):
                obstacle['pos'] = new
            self._update_radius(obstacle)
            obstacle['motion_steps'] = steps+1
        self.time += 1

    def _dynamic_segment_free(self, start, end, radius=0.0):
        """Check the swept disk, including both endpoints.

        This is environment-internal motion; no ground truth is passed to
        the robot.  It uses the same cell model as raycast.
        """
        distance = float(np.linalg.norm(end-start))
        samples = max(2, int(np.ceil(distance/0.1))+1)
        margin = distance/(2*(samples-1))
        for point in np.linspace(start, end, samples):
            if self._wall_clearance(point) <= radius+margin:
                return False
        return True

    def is_occupied_static(self, point):
        x, y = np.asarray(point, dtype=int)
        return (x < 0 or y < 0 or x >= self.size or y >= self.size or
                self.map[y, x] == 1)

    def raycast(self, origin, direction, max_range):
        origin = np.asarray(origin, dtype=float)
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if norm == 0:
            return []
        direction = direction / norm
        result, previous = [], None
        for distance in np.arange(0.5, max_range+0.5, 0.5):
            x, y = np.rint(origin + direction*distance).astype(int)
            if (x, y) == previous:
                continue
            previous = (x, y)
            if x < 0 or y < 0 or x >= self.size or y >= self.size:
                break
            blocked = self.map[y, x] == 1 or self.is_dynamic_occupied((x, y))
            result.append((int(x), int(y), int(blocked)))
            if blocked:
                break
        return result

    def reset(self):
        self.path_history = []
        self.time = 0
        for wall in self.dynamic_walls:
            cells = wall['cells']
            self.map[cells[:, 1], cells[:, 0]] = wall['initial']
            wall['closed'] = bool(wall['initial'])
        return self.start.copy()

    def render(self, robot=None, known=None, frontiers=None, nodes=None,
               edges=None, waypoint=None):
        plt.clf()
        show = self.map if known is None else known
        plt.imshow(show, cmap='gray_r', origin='lower')
        if robot is not None:
            self.path_history.append(np.asarray(robot).copy())
            plt.scatter(robot[0], robot[1], c='blue', s=80)
        if len(self.path_history) > 1:
            path = np.asarray(self.path_history)
            plt.plot(path[:, 0], path[:, 1], linewidth=1.5)
        plt.scatter(self.goal[0], self.goal[1], c='red', s=100)
        if frontiers is not None:
            for f in frontiers:
                f = np.asarray(f)
                if f.ndim == 1:
                    plt.scatter(f[0], f[1], c='green', s=10)
        for obstacle in self.dynamic_obstacles:
            plt.gca().add_patch(Circle(obstacle['pos'], obstacle['radius'],
                                      facecolor='orange', edgecolor='darkorange',
                                      alpha=0.7, zorder=4))
        plt.xlim(0, self.size); plt.ylim(0, self.size); plt.pause(0.02)
