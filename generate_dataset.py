import time
import numpy as np


from maze_env import Maze2D
from robot import Robot
from sensor import RaySensor
from mapping import OccupancyGrid

from frontier import FrontierDetector
from planner import FrontierPlanner
from astar import AStar

from topology import TopologyGraph
from stage import StageDetector
from utils import coverage_rate

from dataset import OfflineDataset
from state import get_state



dataset=OfflineDataset()


episodes=100



for ep in range(episodes):


    print(
        "Episode:",
        ep
    )


    env=Maze2D()


    robot=Robot(
        env.start
    )


    sensor=RaySensor(env)


    mapping=OccupancyGrid(
        env.size
    )


    frontier_detector=FrontierDetector()

    planner=FrontierPlanner()

    astar=AStar()

    topology=TopologyGraph()

    stage_detector=StageDetector()

    stage=0



    for step in range(500):


        scan=sensor.scan(
            robot.pos
        )


        mapping.update(scan)



        nodes=topology.build_graph(
            mapping.grid
        )


        coverage=coverage_rate(
            mapping.grid
        )


        stage=stage_detector.update(
            robot.pos,
            nodes,
            coverage
        )



        frontiers=frontier_detector.detect(
            mapping.grid
        )


        state=get_state(
            robot,
            mapping.grid,
            stage
        )



        distance=np.linalg.norm(
            robot.pos-env.goal
        )


        if distance < 1:

            break



        target=planner.select_frontier(
            robot.pos,
            frontiers,
            env.goal
        )



        if target is None:

            break



        path=astar.search(
            robot.pos,
            target,
            mapping.grid
        )


        if len(path)<2:

            break



        old_pos=robot.pos.copy()


        robot.move_to(
            path[1],
            step=0.5
        )


        action=(
            robot.pos-old_pos
        )



        reward=(
            -np.linalg.norm(
                robot.pos-env.goal
            )
        )



        next_state=get_state(
            robot,
            mapping.grid,
            stage
        )



        dataset.add(
            state,
            action,
            reward,
            next_state,
            stage
        )



dataset.save(
    "large_exploration_dataset.pkl"
)