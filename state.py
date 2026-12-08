import numpy as np


def get_state(robot, grid, stage, frontiers=None, nodes=None):
    grid = np.asarray(grid, dtype=np.float32)
    coverage = float(np.mean(grid != -1))
    frontier_summary = np.zeros(4, dtype=np.float32)
    if frontiers:
        points = np.asarray(frontiers, dtype=np.float32)
        frontier_summary[:] = (len(points), points[:, 0].mean(), points[:, 1].mean(), points[:, 0].std() + points[:, 1].std())
    topology_summary = np.zeros(3, dtype=np.float32)
    if nodes:
        points = np.asarray(nodes, dtype=np.float32)
        topology_summary[:] = (len(points), points[:, 0].mean(), points[:, 1].mean())
    return np.concatenate((robot.pos.astype(np.float32), np.array([coverage, stage], dtype=np.float32), frontier_summary, topology_summary, grid.reshape(-1))).astype(np.float32)
