import numpy as np


class FrontierPlanner:


    def select_frontier(
        self,
        robot_pos,
        frontiers,
        goal
    ):

        if len(frontiers)==0:
            return None


        best=None
        best_score=-1e9


        for f in frontiers:


            robot_distance = np.linalg.norm(
                f-robot_pos
            )


            goal_distance=np.linalg.norm(
                f-goal
            )


            score = (
                -0.5*robot_distance
                -1.0*goal_distance
            )


            if score > best_score:

                best_score=score
                best=f


        return best
