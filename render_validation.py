"""Render a final recorded observation, without opening or altering live windows."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import argparse
from pathlib import Path

from visual_history import ExplorationHistory
from viewer_3d import Maze3DViewer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('replay')
    parser.add_argument('output')
    args = parser.parse_args()
    history = ExplorationHistory.load(args.replay)
    viewer = Maze3DViewer(history.size, history.start, history.goal, open_window=False)
    try:
        viewer.attach_history(history, inspector=False)
        viewer._apply_recorded_frame(len(history.frames)-1)
        viewer.save_image(args.output, width=1280, height=960)
        frame = history.frames[-1]
        print(f'Saved {args.output}; step={frame.step}; robot={frame.robot}; goal={history.goal}; mode={frame.mode}')
    finally:
        viewer.close()


if __name__ == '__main__':
    main()
