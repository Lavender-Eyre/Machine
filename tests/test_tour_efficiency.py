"""Revisit memory must survive set cover and information-aware tour ordering."""
import unittest
from unittest.mock import patch

import numpy as np

from astar import AStar
from exploration_tour import geodesic_cost_maps, geodesic_matrix, order_views
from frontier import FrontierDetector
from sensor import RaySensor


class GeometryOnly:
    range = 12
    directions = RaySensor(None).directions

    @property
    def env(self):
        raise AssertionError('Decision consulted ground truth')

    def scan(self, *args):
        raise AssertionError('Decision performed a physical scan')


class TourEfficiencyTests(unittest.TestCase):
    def test_duplicate_corridor_cost_does_not_change_physical_geodesics(self):
        grid = np.ones((11,11),np.int8)
        grid[1:10,5] = 0
        visits = {(5,y):3 for y in range(1,5)}
        travel,cost = geodesic_cost_maps((5,5),grid,visits,.15)
        self.assertEqual(travel[1,5],travel[9,5])
        self.assertGreater(cost[1,5],cost[9,5])
        self.assertEqual(cost[9,5],travel[9,5])
        self.assertEqual(travel[0,0],-1)
        self.assertEqual(cost[0,0],-1)
        grid[3,5] = -1
        travel,cost = geodesic_cost_maps((5,5),grid,visits,.15)
        self.assertEqual(travel[1,5],-1)
        self.assertEqual(cost[1,5],-1)

    def test_repeat_cost_matrix_remains_symmetric_and_known_free(self):
        grid = np.zeros((9,9),np.int8)
        visits = {(x,4):2 for x in range(2,7)}
        points = [(1,4),(7,4),(4,1)]
        direct = geodesic_matrix(points,grid)
        weighted = geodesic_matrix(points,grid,visits,.15)
        np.testing.assert_allclose(weighted,weighted.T)
        self.assertTrue(np.all(weighted>=direct-1e-8))
        self.assertGreater(weighted[0,1],direct[0,1])

    def test_equal_distance_tour_gathers_large_information_patch_first(self):
        points = np.array([[0,0],[5,0],[0,5],[5,5]],float)
        distance = np.linalg.norm(points[:,None,:]-points[None,:,:],axis=-1)
        baseline = order_views(distance,terminal=3)
        bits = [0,(1<<32)-1,1<<32,0]
        order = order_views(distance,terminal=3,observation_bits=bits)
        self.assertEqual(order[0],0)
        self.assertEqual(order[-1],3)
        self.assertEqual(order[1],1)
        self.assertEqual(set(order),set(baseline))
        length = lambda route:sum(distance[a,b] for a,b in zip(route,route[1:]))
        self.assertLessEqual(length(order),length(baseline)+1e-8)

    def test_information_order_never_exceeds_the_explicit_detour_budget(self):
        rng = np.random.default_rng(17)
        for _ in range(8):
            points = rng.uniform(0,30,(8,2))
            distances = np.linalg.norm(points[:,None,:]-points[None,:,:],axis=-1)
            bits = [0]+[(1<<int(gain))-1 for gain in rng.integers(1,25,6)]+[0]
            baseline = order_views(distances,terminal=7)
            revised = order_views(distances,terminal=7,observation_bits=bits,max_extra_distance=2.)
            cost = lambda route:sum(distances[a,b] for a,b in zip(route,route[1:]))
            self.assertLessEqual(cost(revised),cost(baseline)+2.+1e-8)
            self.assertEqual(revised[0],0)
            self.assertEqual(revised[-1],7)
            self.assertEqual(sorted(revised),list(range(8)))

    def test_repeat_penalty_survives_marginal_set_cover_and_final_choice(self):
        grid = np.ones((17,17),np.int8)
        grid[8,1:16] = 0
        grid[7,1:10] = -1
        left,right = (1,8),(13,8)
        visible = {left:np.arange(7*17+1,7*17+10),right:np.arange(7*17+1,7*17+9)}
        sensor,astar = GeometryOnly(),AStar()
        for repeated,expected in ((False,left),(True,right)):
            detector = FrontierDetector()
            if repeated:
                detector.visited_cells = {(x,8):3 for x in range(1,7)}
            with patch.object(detector,'relevant_observations',
                              side_effect=lambda p,*args:visible.get(tuple(p),np.array([],int))):
                target = detector.select_viewpoint((7,8),detector.detect(grid),grid,
                                                   sensor,astar,exhaustive=True)
            np.testing.assert_array_equal(target,expected)
            self.assertTrue(all(grid[y,x] == 0 for x,y in detector.best_path))
            self.assertGreater(detector.selection_diagnostics['redundant_prediction'],0)
            self.assertGreater(detector.selection_diagnostics['zero_gain'],0)

    def test_diagnostics_accumulate_without_blacklisting_optional_residues(self):
        grid = np.ones((7,52),np.int8)
        grid[3,1:46] = 0
        grid[3,46] = -1
        detector = FrontierDetector()
        for _ in range(2):
            result = detector.select_viewpoint((1,3),detector.detect(grid),grid,
                                                GeometryOnly(),AStar(),exhaustive=True)
            self.assertIsNone(result)
            self.assertFalse(detector.failed)
        self.assertGreater(detector.selection_diagnostics['tiny_residual'],0)
        self.assertEqual(detector.decision_counts['tiny_residual'],
                         2*detector.selection_diagnostics['tiny_residual'])


if __name__ == '__main__':
    unittest.main()
