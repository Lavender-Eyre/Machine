"""MuJoCo display of the robot's observed map, isolated from navigation.

This is a 2.5D extrusion of a planar simulation, not a new physics controller.
No environment/map object is accepted: only the current belief and trajectory.
Coordinates stay in grid units at the API boundary; one cell is 0.5 m visually.
"""
from contextlib import nullcontext
from collections import deque
from pathlib import Path
import os
import sys
import time

import numpy as np
from visual_style import texture_pixels, trail_color, trail_segments


def merged_rectangles(mask):
    """Cover a boolean mask exactly by nonoverlapping rectangles (x0,y0,x1,y1).

    Merge identical row runs vertically. Unlike bounding boxes of connected
    components, these boxes never fill unobserved holes or passage openings.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('Expected a two-dimensional mask')
    active, result = {}, []
    for y, row in enumerate(mask):
        changes = np.flatnonzero(np.diff(np.r_[False, row, False]))
        runs = {(int(a), int(b)) for a, b in zip(changes[::2], changes[1::2])}
        for span in sorted(set(active) - runs):
            result.append((span[0], active.pop(span), span[1], y))
        for span in sorted(runs):
            active.setdefault(span, y)
    for span, y0 in sorted(active.items()):
        result.append((span[0], y0, span[1], mask.shape[0]))
    return result


def compact_trajectory(path):
    """Drop duplicates/collinear interior points, without cutting any corner."""
    result = []
    for point in path:
        point = np.asarray(point, dtype=float)[:2]
        if not np.all(np.isfinite(point)):
            raise ValueError('Trajectory coordinates must be finite')
        if result and np.linalg.norm(point-result[-1]) <= 1e-8:
            continue
        while len(result) >= 2:
            a, b = result[-1]-result[-2], point-result[-1]
            cross = abs(a[0]*b[1]-a[1]*b[0])
            # Preserve reversals, even if the two segments are collinear.
            if np.dot(a, b) <= 0 or cross > 1e-8*max(1., np.linalg.norm(a)*np.linalg.norm(b)):
                break
            result.pop()
        result.append(point.copy())
    return result


def motion_frames(start, heading, path, speed=32.0, fps=60, turn_rate=None):
    """Yield (seconds, position, yaw) along every supplied trajectory segment.

    Translation remains on the accepted polyline. Turning follows the shortest
    angular arc with an eased start/end, slowing translation when needed to
    respect the angular speed. No geometric corner-cutting is introduced.
    """
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError('speed must be finite and positive')
    if not np.isfinite(fps) or not 1 <= fps <= 240:
        raise ValueError('fps must be between 1 and 240')
    if turn_rate is None:
        # Scale the whole animation, including turns, from the original
        # 4 cells/s and 180 degrees/s playback. --speed 4 restores that pace.
        turn_rate = np.pi*(speed/4.0)
    if not np.isfinite(turn_rate) or turn_rate <= 0:
        raise ValueError('turn_rate must be finite and positive')
    position = np.asarray(start, dtype=float).copy()
    heading = float(heading)
    for endpoint in path:
        endpoint = np.asarray(endpoint, dtype=float)
        offset = endpoint-position
        distance = float(np.linalg.norm(offset))
        if distance <= 1e-8:
            continue
        desired = float(np.arctan2(offset[1], offset[0]))
        angle = float(np.arctan2(np.sin(desired-heading), np.cos(desired-heading)))
        # The peak derivative of smoothstep is 1.5, so reserve enough time.
        duration = max(distance/speed, 1.5*abs(angle)/turn_rate)
        count = max(1, int(np.ceil(duration*fps)))
        for frame in range(1, count+1):
            fraction = frame/count
            ease = fraction*fraction*(3-2*fraction)
            yield (duration/count, endpoint.copy() if frame == count else position+offset*fraction,
                   heading+angle*ease)
        position = endpoint.copy()
        heading += angle


def hud_dimensions(width, height):
    """Keep the corner map compact, including on high-DPI or small windows."""
    if width < 144 or height < 176:
        return None
    panel_width = min(180, max(120, int(width)//6))
    return panel_width, min(panel_width+40, int(height)-20)


class Maze3DViewer:
    """Interactive MuJoCo scene; a closed window is never reopened by render()."""

    def __init__(self, size, start, goal, cell_size=0.5, wall_height=2.5,
                 open_window=True, motion_speed=32.0, fps=60, wall_material='stone'):
        if int(size) != size or size <= 0:
            raise ValueError('size must be a positive integer')
        if not np.isfinite(cell_size) or cell_size <= 0:
            raise ValueError('cell_size must be positive and finite')
        if not np.isfinite(wall_height) or wall_height <= 0:
            raise ValueError('wall_height must be positive and finite')
        if not np.isfinite(motion_speed) or motion_speed <= 0:
            raise ValueError('motion_speed must be finite and positive')
        if not np.isfinite(fps) or not 1 <= fps <= 240:
            raise ValueError('fps must be between 1 and 240')
        if wall_material not in ('stone', 'metal'):
            raise ValueError('wall_material must be stone or metal')
        try:
            import mujoco
        except ImportError as exc:
            raise RuntimeError('3D view requires mujoco. Use --view 2d in this environment.') from exc
        self.mj = mujoco
        self.size, self.cell_size, self.wall_height = int(size), float(cell_size), float(wall_height)
        self.motion_speed, self.fps = float(motion_speed), float(fps)
        self.wall_material = wall_material
        self.history = self.dashboard = None
        self._frame = self._pending_frame = None
        self._active_index = self._pending_index = -1
        self._reviewing = False
        self._replay_only = False
        self._replay_camera_sync = False
        self._follow_during_motion = False
        self._last_ui_poll = 0.
        self._hud_cache = None
        self._show_hud, self._heatmap = True, False
        self._show_robot_view = True
        self._robot_renderer = None
        self._robot_scene_grid = None
        self._robot_pixels = self._robot_pixels_key = None
        self._map_pixels = self._map_pixels_key = None
        self._robot_view_toggle = False
        self._main_map_key = self._main_history_key = None
        self._main_map_grid = self._main_history_frame = None
        self._main_scene = None
        self._main_map_count = self._main_history_count = 0
        self._scene_revision = 0
        self._motion_trail = []
        self._last_hud_time = -np.inf
        self._hud_layout_key = None
        self._force_hud = True
        self._frame_draw_cost = 1./self.fps
        self._history_count = 0
        # Display-only sizes: keep the navigator's coordinates and footprint.
        self.robot_body_scale = 2.0
        self.robot_marker_radius = 1.2*self.cell_size
        self.goal_marker_radius = 1.38*self.cell_size
        self.robot_marker_height = (max(self.wall_height, 1.1*self.cell_size)
                                    + self.robot_marker_radius + .25*self.cell_size)
        # At arrival the markers share x/y; separate them vertically so that
        # both the blue robot and red goal remain visible above the walls.
        self.goal_marker_height = (self.robot_marker_height + self.robot_marker_radius
                                   + self.goal_marker_radius + .4*self.cell_size)
        self.start, self.goal = self._point(start), self._point(goal)
        self.robot = self.start.copy()
        self.heading = 0.
        self.frontiers, self.path, self.target = [], [], None
        self._known = None
        self.rectangles = {0: [], 1: [], 2: [], 3: []}
        self.viewer = None
        self.closed = False
        self._camera_reset = False
        self._camera_pan = deque()
        self.model = mujoco.MjModel.from_xml_string(self._model_xml())
        self._materials = {}
        for name in ('stone', 'metal', 'floor', 'unknown'):
            tid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, name+'_tex')
            mid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, name+'_mat')
            pixels = texture_pixels(name, int(self.model.tex_width[tid]))
            begin = int(self.model.tex_adr[tid])
            self.model.tex_data[begin:begin+pixels.size] = pixels.ravel()
            self._materials[name] = (mid, tid)
        self.data = mujoco.MjData(self.model)
        self._update_robot()
        self.camera = mujoco.MjvCamera()
        self._reset_camera(self.camera)
        self._eye_camera = mujoco.MjvCamera()
        self._eye_camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._eye_camera.fixedcamid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, 'robot_eye')
        if open_window:
            if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
                raise RuntimeError('No graphical display. Use WSLg/X11, --view 2d, or --headless.')
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(
                self.model, self.data, key_callback=self._on_key,
                show_left_ui=False, show_right_ui=False)
            with self.viewer.lock():
                self._reset_camera(self.viewer.cam)
            print('3D view: left-drag rotates; Shift + right-drag pans on the map; '
                  'arrow keys pan; wheel zooms; R resets the camera.')

    @staticmethod
    def _point(point):
        point = np.asarray(point, dtype=float)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError('Expected finite (x, y) coordinates')
        return point.copy()

    def _model_xml(self):
        c, h = self.cell_size, self.wall_height
        body_scale = c*self.robot_body_scale
        goal_top = self.goal_marker_height
        center = (self.size-1)*c/2
        width = self.size*c
        gx, gy = self.goal*c
        sx, sy = self.start*c
        return f'''<mujoco model="Unknown maze - 3D exploration">
          <compiler angle="degree"/>
          <option gravity="0 0 0"/>
          <statistic center="{center} {center} 0" extent="{width}"/>
          <visual>
            <global offwidth="1600" offheight="1200"/>
            <quality shadowsize="2048" numslices="16" numstacks="8"/>
            <headlight ambient="0.22 0.22 0.24" diffuse="0.28 0.28 0.28" specular="0.08 0.08 0.08"/>
            <rgba haze="0.14 0.19 0.24 1"/>
            <map znear="0.005" zfar="10" shadowclip="0.6"/>
          </visual>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.20 0.28 0.38" rgb2="0.06 0.09 0.13" width="512" height="3072"/>
            <texture name="stone_tex" type="2d" builtin="flat" width="256" height="256" rgb1=".6 .6 .6"/>
            <texture name="metal_tex" type="2d" builtin="flat" width="256" height="256" rgb1=".6 .6 .6"/>
            <texture name="floor_tex" type="2d" builtin="flat" width="256" height="256" rgb1=".5 .5 .5"/>
            <texture name="unknown_tex" type="2d" builtin="flat" width="256" height="256" rgb1=".2 .2 .2"/>
            <material name="stone_mat" texture="stone_tex" texuniform="true" texrepeat=".5 .5" specular=".12" shininess=".15"/>
            <material name="metal_mat" texture="metal_tex" texuniform="true" texrepeat="1 1" specular=".55" shininess=".5"/>
            <material name="floor_mat" texture="floor_tex" texuniform="true" texrepeat="2 2" specular=".05" shininess=".1"/>
            <material name="unknown_mat" texture="unknown_tex" texuniform="true" texrepeat="2 2" specular="0"/>
          </asset>
          <default><geom group="1" contype="0" conaffinity="0" friction="1 0.1 0.1"/></default>
          <worldbody>
            <light pos="{center-width*.3} {center-width*.25} {width}" dir=".35 .45 -1" directional="true" castshadow="true" diffuse="0.62 0.61 0.56"/>
            <light pos="{center+width*.4} {center} {width*.7}" dir="-.4 .1 -1" directional="true" castshadow="false" diffuse="0.13 0.17 0.22"/>
            <geom type="cylinder" size="{.55*c} 0.012" pos="{sx} {sy} 0.025" rgba="0.12 0.58 0.92 1"/>
            <body name="goal" pos="{gx} {gy} 0">
              <geom type="cylinder" size="{.105*c} {goal_top/2}" pos="0 0 {goal_top/2}" rgba="0.95 0.10 0.05 1"/>
              <geom type="sphere" size="{self.goal_marker_radius}" pos="0 0 {goal_top}" rgba="1 0.07 0.04 1"/>
              <geom type="cylinder" size="{1.1*c} 0.02" pos="0 0 0.035" rgba="0.98 0.1 0.06 1"/>
            </body>
            <body name="robot" mocap="true">
              <camera name="robot_eye" pos="0 0 {min(.75*body_scale, .65*h)}"
                      xyaxes="0 -1 0 .087155743 0 .996194698" fovy="68"/>
              <geom type="box" size="{.31*body_scale} {.23*body_scale} {.13*body_scale}" pos="0 0 {.25*body_scale}" rgba="0.06 0.58 1 1"/>
              <geom type="cylinder" size="{.19*body_scale} {.065*body_scale}" euler="90 0 0" pos="0 {-.28*body_scale} {.2*body_scale}" rgba="0.06 0.08 0.10 1"/>
              <geom type="cylinder" size="{.19*body_scale} {.065*body_scale}" euler="90 0 0" pos="0 {.28*body_scale} {.2*body_scale}" rgba="0.06 0.08 0.10 1"/>
              <geom type="cylinder" size="{.12*body_scale} {.07*body_scale}" pos="0 0 {.45*body_scale}" rgba="0.08 0.92 0.94 1"/>
              <geom type="box" size="{.05*body_scale} {.15*body_scale} {.05*body_scale}" pos="{.31*body_scale} 0 {.26*body_scale}" rgba="0.92 0.98 1 1"/>
            </body>
          </worldbody>
        </mujoco>'''

    def _reset_camera(self, camera):
        camera.type = self.mj.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [(self.size-1)*self.cell_size/2]*2 + [0.]
        camera.distance = self.size*self.cell_size*1.8
        camera.azimuth, camera.elevation = 110., -62.

    def _on_key(self, key):
        if key in (ord('R'), ord('r')):
            self._camera_reset = True
        elif key in (ord('H'), ord('h')):
            self._heatmap = not self._heatmap
        elif key in (ord('M'), ord('m')):
            self._show_hud = not self._show_hud
        elif key in (ord('V'), ord('v')):
            # The callback runs on the UI thread; consume this on the render
            # thread so Matplotlib controls are never changed from GLFW.
            self._robot_view_toggle = not getattr(self, '_robot_view_toggle', False)
        elif key in (262, 263, 264, 265):  # GLFW Right, Left, Down, Up
            # The callback runs on the native UI thread: queue work and change
            # the camera only under the viewer lock in the render thread.
            if not hasattr(self, '_camera_pan'):
                self._camera_pan = deque()
            self._camera_pan.append({262: (.025, 0.), 263: (-.025, 0.),
                                    264: (0., -.025), 265: (0., .025)}[key])

    def _apply_camera_controls(self, camera):
        if self._camera_reset:
            self._reset_camera(camera)
            self._camera_reset = False
        while getattr(self, '_camera_pan', None):
            dx, dy = self._camera_pan.popleft()
            camera.type = self.mj.mjtCamera.mjCAMERA_FREE
            self.mj.mjv_moveCamera(self.model, self.mj.mjtMouse.mjMOUSE_MOVE_H,
                                   dx, dy, camera)

    def is_running(self):
        return not self.closed and (self.viewer is None or self.viewer.is_running())

    def _update_robot(self):
        self.data.mocap_pos[0] = [*(self.robot*self.cell_size), 0.]
        self.data.mocap_quat[0] = [np.cos(self.heading/2), 0., 0., np.sin(self.heading/2)]
        self.mj.mj_forward(self.model, self.data)

    def attach_history(self, history, inspector=True):
        """Attach recorded observations, never an environment or planner."""
        self.history = history
        if inspector and self.viewer is not None:
            from visual_dashboard import ExplorationDashboard
            self.dashboard = ExplorationDashboard(history)
            self.dashboard.playback_step_rate = self.motion_speed

    def set_frame(self, frame):
        # Apply metadata with the new scan at arrival, not before animation.
        self._pending_frame = frame
        if self.history is not None:
            if self.history.frames and self.history.frames[-1] is frame:
                self._pending_index = len(self.history.frames)-1
            else:
                self._pending_index = next(i for i,f in enumerate(self.history.frames) if f is frame)

    def _robot_view_visible(self):
        visible = getattr(self.dashboard, 'robot_view_enabled',
                          getattr(self, '_show_robot_view', False))
        return not visible if getattr(self, '_robot_view_toggle', False) else visible

    def _consume_robot_view_toggle(self):
        if getattr(self, '_robot_view_toggle', False):
            visible = self._robot_view_visible()
            self._robot_view_toggle = False
            self._show_robot_view = visible
            if self.dashboard is not None:
                self.dashboard.robot_view_enabled = visible

    def _render_robot_view(self, width, height):
        """A virtual eye in the displayed belief, never a ground-truth camera.

        Reuse a small offscreen context, hide the robot/virtual markers, and
        leave the freely controlled overview camera entirely untouched.
        """
        from PIL import Image
        from robot_camera import decorate_robot_view
        key = (tuple(self.robot), float(self.heading), id(self._known),
               self._active_index, self._reviewing, self._replay_only, width, height)
        if key == self._robot_pixels_key:
            return self._robot_pixels
        if self._robot_renderer is None:
            self._robot_renderer = self.mj.Renderer(
                self.model, width=320, height=180,
                max_geom=max(20000, self.size*self.size*6+100))
            self._robot_scene_grid = None
        renderer = self._robot_renderer
        if self._robot_scene_grid is not self._known or renderer.scene.ngeom == 0:
            option = self.mj.MjvOption()
            option.geomgroup[1] = 0  # car and virtual goal/start markers
            renderer.update_scene(self.data, camera=self._eye_camera, scene_option=option)
            self._fill_scene(renderer.scene, overlays=False)
            self._robot_scene_grid = self._known
        else:
            # Between scans only the eye moves. Keep the same known wall
            # geometry instead of rebuilding thousands of faces each frame.
            self.mj.mjv_updateCamera(self.model, self.data, self._eye_camera, renderer.scene)
            self.mj.mjv_makeLights(self.model, self.data, renderer.scene)
        # The small eye view uses textured lighting without an extra shadow
        # pass every animation frame. The overview retains its wall shadows.
        renderer.scene.flags[self.mj.mjtRndFlag.mjRND_SHADOW] = False
        rgb = renderer.render()
        rgb = np.asarray(Image.fromarray(rgb).resize((width, height-36)))
        pixels = decorate_robot_view(rgb, step=getattr(self._frame, 'step', None),
                                     reviewing=self._reviewing or self._replay_only)
        self._robot_pixels_key, self._robot_pixels = key, pixels
        return pixels

    def _overlay_panels(self, width, height):
        from robot_camera import inset_layout
        layout = inset_layout(width, height, show_map=self._show_hud,
                              show_robot=self._robot_view_visible(),
                              has_history=self.history is not None and self._active_index >= 0)
        panels = []
        for name, (left, top, w, h) in layout.items():
            if name == 'map':
                from visual_dashboard import render_hud
                key = id(self.history), self._active_index, w, h
                if key != getattr(self, '_map_pixels_key', None):
                    self._map_pixels = render_hud(self.history, self._active_index,
                                                  width=w, height=h, compact=True)
                    self._map_pixels_key = key
                pixels = self._map_pixels
            else:
                pixels = self._render_robot_view(w, h)
            panels.append((left, top, w, h, pixels))
        return panels

    def _update_hud(self):
        if self.viewer is None or not hasattr(self.viewer, 'set_images'):
            return
        self._consume_robot_view_toggle()
        viewport = self.viewer.viewport
        key = (self._active_index, id(self._known), tuple(self.robot), float(self.heading),
               viewport.width, viewport.height, viewport.left, viewport.bottom,
               self._reviewing, self._replay_only, self._show_hud, self._robot_view_visible())
        if key == self._hud_cache:
            return
        layout_key = (viewport.width, viewport.height, viewport.left, viewport.bottom,
                      self._show_hud, self._robot_view_visible(), self._reviewing, self._replay_only)
        now = time.perf_counter()
        # Uploading overlays waits for the native GL thread. Bound that work
        # to 20 Hz during motion; seek, resize and visibility remain immediate.
        if (layout_key == getattr(self, '_hud_layout_key', None)
                and not getattr(self, '_force_hud', False)
                and now-getattr(self, '_last_hud_time', -np.inf) < .05):
            return
        panels = self._overlay_panels(viewport.width, viewport.height)
        if panels:
            self.viewer.set_images([
                (self.mj.MjrRect(viewport.left+x, viewport.bottom+viewport.height-y-h, w, h), pixels)
                for x, y, w, h, pixels in panels])
        else:
            self.viewer.clear_images()
        self._hud_cache = key
        self._hud_layout_key = layout_key
        self._last_hud_time = time.perf_counter()
        self._force_hud = False

    def _apply_recorded_frame(self, index, animate=False):
        frame = self.history.frames[index]
        trajectory = self.history.trajectory(index)
        if animate:
            base_speed = self.motion_speed
            self.motion_speed *= getattr(self.dashboard, 'playback_speed', 1.)
            self._follow_during_motion = True
            try:
                self.set_frame(frame)
                return self.render(frame.robot, frame.grid, frame.frontiers, trajectory, frame.target)
            finally:
                self.motion_speed = base_speed
                self._follow_during_motion = False
        self.robot = np.asarray(frame.robot, float).copy()
        self.path = compact_trajectory(trajectory)
        if len(self.path) >= 2:
            direction = self.path[-1]-self.path[-2]
            self.heading = float(np.arctan2(direction[1], direction[0]))
        else:
            self.heading = 0.
        self.heading = float(getattr(frame, 'heading', self.heading))
        self._history_count = len(trajectory)
        self._known = frame.grid.copy()
        self.rectangles = {value: merged_rectangles(frame.grid == value) for value in range(4)}
        self.frontiers = [p.copy() for p in frame.frontiers]
        self.target = None if frame.target is None else frame.target.copy()
        self._frame, self._active_index = frame, index
        self._pending_frame, self._pending_index = None, -1
        self._hud_cache = None
        self._force_hud = True
        self._motion_trail = []
        self._scene_revision = getattr(self, '_scene_revision', 0)+1
        self._replay_camera_sync = True
        return self._draw_current()

    def _sync_replay_camera(self, camera):
        """Compatibility hook: the robot inset follows, the overview stays free."""
        self._replay_camera_sync = False

    def _pump_inspector(self):
        dashboard = self.dashboard
        if dashboard is None or dashboard.closed:
            return
        now = time.perf_counter()
        if now-self._last_ui_poll < .03:
            return
        self._last_ui_poll = now
        dashboard.live_index = (len(self.history.frames)-1 if self._replay_only
                                else max(0, self._active_index))
        dashboard.poll(advance=not self._reviewing)
        if self._reviewing:
            return
        if dashboard.live:
            if self._replay_only and self._active_index != dashboard.live_index:
                self._apply_recorded_frame(dashboard.live_index)
            return
        # Pause the control thread while inspecting history. The live map,
        # Robot and dataset are never mutated, and native camera controls stay
        # active in their own thread. Restore the exact live display on return.
        fields = ('robot','heading','path','_known','rectangles','frontiers','target',
                  '_frame','_active_index','_pending_frame','_pending_index','_history_count')
        saved = {name: getattr(self, name) for name in fields}
        # render() appends interpolated positions to its display path in place.
        saved['path'] = [point.copy() for point in self.path]
        saved['_motion_trail'] = [point.copy() for point in getattr(self, '_motion_trail', [])]
        camera = getattr(self.viewer, 'cam', None)
        saved_camera = None
        if camera is not None:
            with self.viewer.lock():
                saved_camera = {name: getattr(camera, name) for name in
                                ('type', 'azimuth', 'elevation', 'distance')}
                saved_camera['lookat'] = camera.lookat.copy()
        self._reviewing = True
        try:
            shown = None
            style = None
            while self.is_running() and not dashboard.closed and not dashboard.live:
                was_playing = dashboard.playing
                dashboard.poll()
                index = max(0, min(dashboard.index, len(self.history.frames)-1))
                viewport = getattr(self.viewer, 'viewport', None)
                viewport_size = (getattr(viewport, 'width', 0), getattr(viewport, 'height', 0))
                if index != shown:
                    animate = (shown is not None and (was_playing or dashboard.playing)
                               and index == self._active_index+1)
                    self._apply_recorded_frame(index, animate=animate)
                    shown = index
                elif (self._camera_reset or getattr(self, '_camera_pan', None)
                      or style != (self._heatmap, self._show_hud,
                                   self._robot_view_visible(), viewport_size)):
                    self._draw_current()
                style = self._heatmap, self._show_hud, self._robot_view_visible(), viewport_size
                time.sleep(.015)
        finally:
            for name,value in saved.items():
                setattr(self, name, value)
            self._reviewing = False
            self._hud_cache = None
            self._force_hud = True
            self._scene_revision = getattr(self, '_scene_revision', 0)+1
            self._replay_camera_sync = False
            if saved_camera is not None and not self._replay_only and self.is_running():
                with self.viewer.lock():
                    for name, value in saved_camera.items():
                        if name == 'lookat':
                            camera.lookat[:] = value
                        else:
                            setattr(camera, name, value)
            if self.is_running():
                if self._replay_only:
                    self._apply_recorded_frame(len(self.history.frames)-1)
                else:
                    self._draw_current()

    def _update_main_scene(self, scene):
        """Keep map/history prefixes intact while only the robot moves."""
        map_key = (id(scene), id(self._known), self._heatmap,
                   id(self._frame) if self._heatmap else None)
        if map_key != self._main_map_key:
            self._fill_scene(scene, clear=True, part='map')
            self._main_scene = scene
            self._main_map_key, self._main_map_grid = map_key, self._known
            self._main_map_count = scene.ngeom
            self._main_history_key = None
        history_key = (self._scene_revision, id(self._frame), self._reviewing, self._replay_only)
        if history_key != self._main_history_key:
            scene.ngeom = self._main_map_count
            self._fill_scene(scene, part='history')
            self._main_history_key, self._main_history_frame = history_key, self._frame
            self._main_history_count = scene.ngeom
            self._motion_trail = [self.robot.copy()]
        scene.ngeom = self._main_history_count
        self._fill_scene(scene, part='moving')

    def _draw_current(self):
        if not self.is_running():
            self.closed = True
            return False
        with self.viewer.lock() if self.viewer is not None else nullcontext():
            self._update_robot()
            if self.viewer is not None:
                self._apply_camera_controls(self.viewer.cam)
                if self._replay_camera_sync or self._follow_during_motion:
                    self._sync_replay_camera(self.viewer.cam)
                self._update_main_scene(self.viewer.user_scn)
        if self.viewer is not None:
            self._update_hud()
            if hasattr(self.viewer, 'set_texts'):
                known = 0. if self._known is None else np.mean(self._known != -1)
                frame = self._frame
                details = ('' if frame is None else
                           f'Step {frame.step} | {frame.mode} | Path {frame.path_length:.1f}\n')
                self.viewer.set_texts((None, None,
                    ('REPLAY' if self._reviewing else 'LIVE')+f' | Known {known:.1%} | '
                    f'{self.motion_speed:g} cells/s target\n'+details+
                    'Shift+right-drag / Arrows: pan\n'
                    'M: map | V: robot view | H: map confidence | R: reset', None))
            self.viewer.sync()
        return self.is_running()

    def _pending_motion(self, robot, path):
        """Recover skipped accepted points instead of joining render endpoints."""
        if not path:
            return [robot]
        if np.linalg.norm(path[-1]-robot) > 1e-5:
            raise ValueError('The displayed trajectory must end at robot position')
        if (0 < self._history_count <= len(path) and
                np.linalg.norm(path[self._history_count-1]-self.robot) <= 1e-5):
            return path[self._history_count:]
        for index, point in enumerate(path):
            if np.linalg.norm(point-self.robot) <= 1e-5:
                return path[index+1:]
        raise ValueError('Trajectory must include the previously displayed robot position')

    def _present(self):
        began = time.perf_counter()
        if not self._draw_current():
            return False
        cost = time.perf_counter()-began
        self._frame_draw_cost = .75*getattr(self, '_frame_draw_cost', cost)+.25*cost
        self._pump_inspector()
        return self.is_running()

    def _commit_display(self, robot, known, raw_path, frontiers, target):
        """Publish the new observation in the same frame as its arrival pose."""
        self.robot = robot.copy()
        self._history_count = len(raw_path)
        if self._known is None or not np.array_equal(known, self._known):
            self._known = known.copy()
            self.rectangles = {value: merged_rectangles(known == value) for value in range(4)}
        self.frontiers = [] if frontiers is None else [self._point(p) for p in frontiers]
        self.path = compact_trajectory(raw_path)
        self._motion_trail = []
        self._scene_revision = getattr(self, '_scene_revision', 0)+1
        self.target = None if target is None else self._point(target)
        if getattr(self, '_pending_frame', None) is not None:
            self._frame, self._active_index = self._pending_frame, self._pending_index
            self._pending_frame, self._pending_index = None, -1
            self.heading = float(getattr(self._frame, 'heading', self.heading))

    def render(self, robot, known, frontiers=None, path=None, target=None):
        if not self.is_running():
            self.closed = True
            return False
        known = np.asarray(known)
        if known.shape != (self.size, self.size) or not np.isin(known, [-1, 0, 1, 2, 3]).all():
            raise ValueError('Expected occupancy grid of matching size with values -1,0,1,2,3')
        robot = self._point(robot)
        raw_path = [] if path is None else [self._point(p) for p in path]
        pending = self._pending_motion(robot, raw_path)
        if self.viewer is not None and self._known is not None:
            if not self.path:
                self.path = [self.robot.copy()]
            self._motion_trail = [self.robot.copy()]
            # Avoid stretching motion just to render all 60 interpolation
            # samples on a slower GPU. Endpoints and every corner remain
            # mandatory; only redundant samples along each segment are fewer.
            draw_cost = max(1e-6, getattr(self, '_frame_draw_cost', 1./self.fps))
            effective_fps = min(self.fps, max(10., 1./draw_cost))
            frames = iter(motion_frames(self.robot, self.heading, pending,
                                       self.motion_speed, effective_fps))
            current = next(frames, None)
            while current is not None:
                dt, position, heading = current
                following = next(frames, None)
                # Rendering counts towards this frame's time budget. An
                # expensive frame must not also pay a full extra sleep.
                deadline = time.perf_counter()+dt
                self.robot, self.heading = position, heading
                # Compact only the tail; long histories do not need to be
                # rescanned on every animation frame. Real corners are kept.
                tail = self.path[-2:]+[position]
                self.path[-min(2, len(self.path)):] = compact_trajectory(tail)
                motion_tail = self._motion_trail[-2:]+[position]
                self._motion_trail[-min(2, len(self._motion_trail)):] = compact_trajectory(motion_tail)
                if following is None:
                    # One arrival frame, including its newly observed map,
                    # instead of drawing the same terminal pose twice.
                    self._commit_display(robot, known, raw_path, frontiers, target)
                if not self._present():
                    self.closed = True
                    return False
                while time.perf_counter() < deadline:
                    if not self.is_running():
                        self.closed = True
                        return False
                    time.sleep(min(.02, max(0., deadline-time.perf_counter())))
                if following is None:
                    return self.is_running()
                current = following
        else:
            # Offscreen exports/headless checks stay fast and deterministic.
            previous = self.robot
            for endpoint in pending:
                delta = endpoint-previous
                if np.linalg.norm(delta) > 1e-8:
                    self.heading = float(np.arctan2(delta[1], delta[0]))
                previous = endpoint
        self._commit_display(robot, known, raw_path, frontiers, target)
        return self._present()

    def _fill_scene(self, scene, clear=False, overlays=True, part='all'):
        if clear:
            scene.ngeom = 0
        mj, c = self.mj, self.cell_size
        identity = np.eye(3).ravel()

        def geom(kind, size, pos, rgba, segment=None, material=None, emission=0., rotation=None,
                 cast_shadow=False):
            if scene.ngeom >= scene.maxgeom:
                raise RuntimeError('3D scene capacity exceeded; use --view 2d for this large scene.')
            g = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float),
                           identity if rotation is None else np.asarray(rotation, float).ravel(),
                           np.asarray(rgba, np.float32))
            g.category = mj.mjtCatBit.mjCAT_STATIC if cast_shadow else mj.mjtCatBit.mjCAT_DECOR
            g.transparent = bool(rgba[3] < 1.)
            g.shininess, g.specular = .2, .15
            g.emission = emission
            if material is not None:
                g.matid, g.texid = self._materials[material]
                g.texuniform = 1
                g.texrepeat[:] = (.5, .5) if material == 'stone' else (2, 2)
                g.shininess, g.specular = ((.5, .55) if material == 'metal' else (.15, .08))
            if segment is not None:
                mj.mjv_connector(g, kind, size[0], segment[0], segment[1])
            scene.ngeom += 1

        if part in ('all', 'map'):
            # Display floor receives wall shadows but does not cast a shadow onto
            # itself (avoids large-plane shadow acne on some WSL GPU drivers).
            center, width = (self.size-1)*c/2, self.size*c
            geom(mj.mjtGeom.mjGEOM_PLANE, [width/2, width/2, .01], [center, center, -.025],
                 (1., 1., 1., 1.), material='unknown')
            colors = {0: (1., 1., 1., 1.), 1: (1., 1., 1., 1.),
                      2: (.95, .49, .17, 1.), 3: (.7, .22, .19, 1.)}
            for value, rectangles in self.rectangles.items():
                height = .018 if value == 0 else self.wall_height
                if value == 0 and overlays and self._heatmap and self._frame is not None:
                    levels = np.minimum(3, (self._frame.confidence*4).astype(int))
                    for level in range(4):
                        tint = (.2+.16*level, .36+.13*level, .55+.07*level, 1.)
                        for x0,y0,x1,y1 in merged_rectangles((self._known == 0) & (levels == level)):
                            geom(mj.mjtGeom.mjGEOM_BOX,
                                 [(x1-x0)*c/2,(y1-y0)*c/2,height/2],
                                 [(x0+x1-1)*c/2,(y0+y1-1)*c/2,height/2], tint)
                    continue
                for x0, y0, x1, y1 in rectangles:
                    geom(mj.mjtGeom.mjGEOM_BOX,
                         [(x1-x0)*c/2, (y1-y0)*c/2, height/2],
                         [(x0+x1-1)*c/2, (y0+y1-1)*c/2, height/2], colors[value],
                         material=('floor' if value == 0 else self.wall_material) if value < 2 else None,
                         cast_shadow=value > 0)
                    if value == 1:
                        # MuJoCo's 2D texture projection is along local z. Put
                        # textured surfaces on all four vertical faces to prevent
                        # the top texture stretching into stripes down the walls.
                        hx, hy = (x1-x0)*c/2, (y1-y0)*c/2
                        cx, cy = (x0+x1-1)*c/2, (y0+y1-1)*c/2
                        for half_width, pos, rotation in (
                            (hx, [cx, cy-hy-.003, height/2], [[1,0,0],[0,0,-1],[0,1,0]]),
                            (hx, [cx, cy+hy+.003, height/2], [[-1,0,0],[0,0,1],[0,1,0]]),
                            (hy, [cx-hx-.003, cy, height/2], [[0,0,-1],[-1,0,0],[0,1,0]]),
                            (hy, [cx+hx+.003, cy, height/2], [[0,0,1],[1,0,0],[0,1,0]])):
                            geom(mj.mjtGeom.mjGEOM_PLANE, [half_width, height/2, .01], pos,
                                 colors[value], material=self.wall_material, rotation=rotation)
        if not overlays or part == 'map':
            return
        if part in ('all', 'history'):
            frame = self._frame
            if frame is not None and (self._reviewing or self._replay_only):
                # These are the actual sampled cells, not a synthetic sensor cone:
                # the existing lidar is omnidirectional and its rays stop at walls.
                scan_mask = np.zeros_like(self._known, dtype=bool)
                for x, y, value in frame.scan:
                    if value == 0 and self._known[int(y), int(x)] == 0:
                        scan_mask[int(y), int(x)] = True
                for x0, y0, x1, y1 in merged_rectangles(scan_mask):
                    geom(mj.mjtGeom.mjGEOM_BOX,
                         [(x1-x0)*c/2, (y1-y0)*c/2, .002],
                         [(x0+x1-1)*c/2, (y0+y1-1)*c/2, .028],
                         (.10, .72, .94, .32), emission=.25)
            for a, b, progress in trail_segments(self.path, max_length=4.0):
                radius = (.055+.035*progress)*c
                z = .018+radius+.018  # keep the entire ribbon above the floor
                geom(mj.mjtGeom.mjGEOM_LINE, [2.5, 0., 0.], [0., 0., 0.],
                     trail_color(progress), segment=([*(a*c), z], [*(b*c), z]),
                     emission=.2+.3*progress)
            for p in self.frontiers:
                geom(mj.mjtGeom.mjGEOM_SPHERE, [.14*c, 0., 0.],
                     [*(p*c), .12], (.28, .83, .34, 1.))
            if self.target is not None:
                geom(mj.mjtGeom.mjGEOM_CYLINDER, [.38*c, .025, 0.],
                     [*(self.target*c), .07], (.98, .75, .13, 1.))
        if part in ('all', 'moving'):
            for a, b in zip(getattr(self, '_motion_trail', []), getattr(self, '_motion_trail', [])[1:]):
                geom(mj.mjtGeom.mjGEOM_LINE, [2.5, 0., 0.], [0., 0., 0.],
                     trail_color(1.), segment=([*(a*c), .11], [*(b*c), .11]), emission=.5)
            frame = self._frame
            if frame is not None and len(frame.planned_path) > 1:
                plan = frame.planned_path.copy()
                plan[0] = self.robot
                for a,b in zip(plan, plan[1:]):
                    distance = float(np.linalg.norm(b-a))
                    if distance < 1e-8:
                        continue
                    for offset in np.arange(0., distance, .8):
                        left, right = a+(b-a)*offset/distance, a+(b-a)*min(distance,offset+.48)/distance
                        geom(mj.mjtGeom.mjGEOM_LINE, [2., 0., 0.], [0., 0., 0.],
                             (1., .69, .16, 1.), segment=([*(left*c), .10], [*(right*c), .10]), emission=.4)
            # A blue locator remains visible above walls at a zoomed-out camera.
            top = self.robot_marker_height
            xy = self.robot*c
            geom(mj.mjtGeom.mjGEOM_CAPSULE, [.075*c, 0., 0.], [0., 0., 0.],
                 (.03, .65, 1., 1.), segment=([*xy, .5*c*self.robot_body_scale], [*xy, top]))
            geom(mj.mjtGeom.mjGEOM_SPHERE, [self.robot_marker_radius, 0., 0.],
                 [*xy, top], (.03, .65, 1., 1.))

    def save_image(self, filename, width=1280, height=960):
        """Render the same observed scene offscreen (for figures and testing)."""
        from matplotlib import image
        with self.mj.Renderer(self.model, height=height, width=width,
                              max_geom=max(20000, self.size*self.size*2+len(self.path)+100)) as renderer:
            renderer.update_scene(self.data, camera=self.camera)
            self._fill_scene(renderer.scene)
            pixels = renderer.render()
        for x, y, w, h, panel in self._overlay_panels(width, height):
            pixels[y:y+h, x:x+w] = panel
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        image.imsave(str(filename), pixels)
        return filename

    def wait_until_closed(self):
        """Retain the terminal scene, permitting camera movement but no motion."""
        if self.viewer is None:
            return
        try:
            while self.is_running():
                self._present()
                time.sleep(.03)
        finally:
            self.close()

    def close(self):
        self.closed = True
        if self.viewer is not None:
            self.viewer.close()
        if self.dashboard is not None:
            self.dashboard.close()
        if getattr(self, '_robot_renderer', None) is not None:
            self._robot_renderer.close()
            self._robot_renderer = None


def replay_session(filename, speed=32., fps=60, wall_height=2.5,
                   wall_material='stone', inspector=True):
    """Open a recorded run without constructing an environment or planner."""
    from visual_history import ExplorationHistory
    history = ExplorationHistory.load(filename)
    if not len(history):
        raise ValueError('The replay contains no frames')
    viewer = Maze3DViewer(history.size, history.start, history.goal,
                         cell_size=history.cell_size, wall_height=wall_height,
                         motion_speed=speed, fps=fps, wall_material=wall_material)
    viewer._replay_only = True
    try:
        viewer.attach_history(history, inspector=inspector)
        viewer._apply_recorded_frame(0 if inspector else len(history)-1)
        if viewer.dashboard is not None:
            viewer.dashboard.live = False
            viewer.dashboard.update(index=0)
        viewer.wait_until_closed()
    finally:
        viewer.close()
