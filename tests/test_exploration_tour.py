"""Safety and task semantics of belief-only regional coverage planning."""
import unittest
import numpy as np
from astar import AStar
from frontier import FrontierDetector
from sensor import RaySensor
from exploration_tour import geodesic_matrix, order_views


class GeometryOnly:
    range = 12
    directions = RaySensor(None).directions

    @property
    def env(self):
        raise AssertionError('Online planner accessed the true environment')

    def scan(self, *args):
        raise AssertionError('Candidate evaluation executed a real sensor scan')


class TourTests(unittest.TestCase):
    def test_known_walls_not_euclidean_proximity_determine_travel(self):
        grid = np.ones((9,9),np.int8)
        grid[1:8,1:8] = 0
        grid[1:7,4] = 1
        points = [(3,2),(5,2),(3,7),(5,7)]
        distance = geodesic_matrix(points,grid)
        self.assertGreater(distance[0,1],10.)
        self.assertEqual(distance[2,3],2.)
        np.testing.assert_allclose(distance,distance.T)
        grid[7,4] = -1
        self.assertTrue(np.isinf(geodesic_matrix(points,grid)[0,1]))

    def test_route_keeps_goal_last_and_does_not_visit_it_early(self):
        points = np.array([[0,0],[8,0],[3,0],[5,0],[10,0]],float)
        distance = np.linalg.norm(points[:,None,:]-points[None,:,:],axis=-1)
        order = order_views(distance,terminal=4)
        self.assertEqual(order,[0,2,3,1,4])
        self.assertEqual(order_views(distance[:-1,:-1]),[0,2,3,1])

    def test_unknown_enclosed_by_observed_walls_is_irrelevant(self):
        grid = np.zeros((12,12),np.int8)
        grid[5:8,5:8] = 1
        grid[6,6] = -1
        detector = FrontierDetector()
        detector._access_root = (2,2)
        # Connectivity, not actual hidden contents, determines relevance.
        cells = detector.relevant_observations((4,4),grid,GeometryOnly())
        self.assertNotIn(6*12+6,cells)
        grid[5,6] = -1  # an unobserved possible opening must remain eligible
        cells = detector.relevant_observations((6,4),grid,GeometryOnly())
        self.assertIn(6*12+6,cells)

    def test_selection_reads_only_belief_and_keeps_all_motion_known_free(self):
        grid = np.full((35,35),-1,np.int8)
        grid[0,:] = grid[-1,:] = grid[:,0] = grid[:,-1] = 1
        grid[3:20,3:20] = 0
        grid[7:17,12] = 1
        before = grid.copy()
        planner,astar = FrontierDetector(),AStar()
        target = planner.select_viewpoint((5,5),planner.detect(grid),grid,GeometryOnly(),astar)
        self.assertIsNotNone(target)
        self.assertTrue(all(grid[y,x] == 0 for x,y in planner.best_path))
        smoothed = astar.smooth_path((5,5),planner.best_path,grid)
        self.assertTrue(astar.path_is_free(smoothed[0],smoothed[1:],grid))
        self.assertEqual(grid[int(target[1]),int(target[0])],0)
        np.testing.assert_array_equal(before,grid)

    def test_fractional_same_cell_can_align_instead_of_false_exhaustion(self):
        grid = np.ones((7,7),np.int8)
        grid[3,3] = 0
        grid[3,4] = -1
        planner,astar = FrontierDetector(),AStar()
        target = planner.select_viewpoint((3.2,3.2),planner.detect(grid),grid,
                                           GeometryOnly(),astar,exhaustive=True,allow_low_gain=True)
        np.testing.assert_array_equal(target,[3,3])
        self.assertEqual(len(planner.best_path),1)
        motion = astar.smooth_path((3.2,3.2),planner.best_path,grid)
        self.assertEqual(len(motion),2)
        grid[3,4] = 1
        planner.mark_reached(target)
        self.assertIsNone(planner.select_viewpoint((3,3),planner.detect(grid),grid,
                                                   GeometryOnly(),astar,exhaustive=True,allow_low_gain=True))

    def test_remaining_small_frontier_kept_for_complete_coverage(self):
        grid = np.ones((7,50),np.int8)
        grid[3,1:47] = 0
        grid[3,47] = -1
        planner = FrontierDetector()
        clusters = planner.detect(grid)
        self.assertIsNone(planner.select_viewpoint((1,3),clusters,grid,GeometryOnly(),AStar(),exhaustive=True))
        self.assertGreater(planner.deferred_count,0)
        target = planner.select_viewpoint((1,3),clusters,grid,GeometryOnly(),AStar(),
                                          exhaustive=True,allow_low_gain=True)
        self.assertIsNotNone(target)
        self.assertEqual(planner.best_kind,'recovery')


if __name__ == '__main__':
    unittest.main(verbosity=2)
