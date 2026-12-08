import numpy as np


class Robot:

    def __init__(self, pos):

        self.pos = np.array(
            pos,
            dtype=np.float32
        )


    def move_to(self, target, step=0.5):

        target = np.array(
            target,
            dtype=np.float32
        )

        direction = target - self.pos

        distance = np.linalg.norm(direction)


        if distance < step:

            self.pos = target.astype(np.float32)


        else:

            direction = direction / distance

            self.pos = (
                self.pos +
                direction * np.float32(step)
            ).astype(np.float32)


        return self.pos
