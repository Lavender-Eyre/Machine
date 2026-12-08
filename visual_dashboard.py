"""Belief-only exploration HUD and inspectable replay dashboard.

No world model is accepted here. Every displayed value comes from the selected
history frame or its past; replay must never expose a future observation.
"""
import time
import textwrap

import numpy as np

from visual_metrics import ReplayAnalysis


BACKGROUND = '#101b28'
FOREGROUND = '#e1edf5'


def _index(history, index):
    if not history.frames:
        raise ValueError('History must contain at least one frame')
    return int(np.clip(len(history.frames) - 1 if index is None else index,
                       0, len(history.frames) - 1))


def _points(value):
    array = np.asarray(value if value is not None else [], dtype=float)
    return array.reshape(-1, 2) if array.size else np.empty((0, 2))


def _colors(frame, view='count', freshness=None):
    """Known cells only; map confidence is deliberately not SLAM uncertainty."""
    grid = np.asarray(frame.grid)
    if view == 'freshness':
        ages = np.asarray(freshness)
        if ages.shape != grid.shape:
            raise ValueError('Freshness must match the map shape')
        values = 1. - np.clip(ages / max(1., float(frame.step)), 0., 1.)
    elif view == 'confidence':
        values = np.clip(np.asarray(frame.confidence, dtype=float), 0., 1.)
    else:
        counts = np.asarray(frame.observation_count, dtype=float)
        values = np.log1p(counts) / max(1., float(np.log1p(counts.max())))
    rgb = np.empty(grid.shape + (3,), dtype=np.uint8)
    rgb[:] = (16, 27, 40)
    low = np.array([38, 76, 89.])
    high = np.array([110, 216, 205.])
    rgb[grid == 0] = (low + values[..., None] * (high-low))[grid == 0]
    if view == 'freshness':
        # Observing a cell is not the same as physically passing through it.
        rgb[(grid == 0) & (ages < 0)] = (78, 89, 99)
    rgb[grid == 1] = (174, 177, 181)
    return rgb


def _trajectory_colors(n):
    amount = np.linspace(0., 1., max(1, n))[:, None]
    return np.array([.12, .27, .48]) + amount * np.array([.13, .68, .50])


def render_hud(history, index=None, width=None, height=None, compact=False):
    """Return a belief-only RGB panel, optionally a small 3D corner overlay.

    The full panel defaults to 300 x 410; compact defaults to 180 x 220 and
    keeps the map and two status lines. Explicit dimensions override either
    preset. The separate inspector retains its complete plots and controls.
    """
    from PIL import Image, ImageDraw, ImageFont

    index = _index(history, index)
    width = int((180 if compact else 300) if width is None else width)
    height = int((220 if compact else 410) if height is None else height)
    min_width, min_height = (120, 156) if compact else (160, 240)
    if width < min_width or height < min_height:
        raise ValueError('HUD dimensions must be at least {} x {}'.format(
            min_width, min_height))
    frame = history.frames[index]
    canvas = Image.new('RGB', (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    margin = min(12, max(8, width//15)) if compact else 12
    map_y = 24 if compact else 36
    map_size = min(width-2*margin, height-map_y-40) if compact else min(
        width-2*margin, height-145)
    map_x = (width-map_size)//2
    playback = 'LIVE' if index == len(history.frames)-1 else 'REPLAY'

    def compact_text(y, text):
        # Fit the entire line, including unusually large step/path values,
        # instead of allowing Pillow to clip it at the edge of a small HUD.
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        line = Image.new('RGBA', (max(1, right-left), max(1, bottom-top)))
        ImageDraw.Draw(line).text((-left, -top), text, fill=FOREGROUND, font=font)
        available_width = width-2*margin
        available_height = min(12, height-y-4)
        scale = min(1., available_width/line.width, available_height/line.height)
        if scale < 1.:
            resizing = getattr(Image, 'Resampling', Image).LANCZOS
            line = line.resize((max(1, int(line.width*scale)),
                                max(1, int(line.height*scale))), resizing)
        canvas.paste(line, (margin, y), line)

    if compact:
        compact_text(7, playback+' | '+str(frame.mode).upper())
    else:
        draw.text((margin, 10), 'EXPLORATION / '+playback,
                  fill=FOREGROUND, font=font)
    # PIL's row zero is the top; navigation uses y-up coordinates.
    base = Image.fromarray(np.flipud(_colors(frame)), mode='RGB')
    resampling = getattr(Image, 'Resampling', Image).NEAREST
    canvas.paste(base.resize((map_size, map_size), resampling), (map_x, map_y))
    draw.rectangle((map_x, map_y, map_x+map_size-1, map_y+map_size-1),
                   outline=(65, 84, 103))
    rows, cols = frame.grid.shape

    def project(pos):
        x, y = np.asarray(pos, dtype=float)[:2]
        return (map_x + (x+.5)*map_size/cols,
                map_y + (rows-y-.5)*map_size/rows)

    trajectory = _points(history.trajectory(index))
    colors = _trajectory_colors(max(0, len(trajectory)-1))
    for j in range(1, len(trajectory)):
        draw.line((project(trajectory[j-1]), project(trajectory[j])),
                  fill=tuple((colors[j-1]*255).astype(int)), width=2)
    planned = _points(frame.planned_path)
    if len(planned) > 1:
        # Solid gold is a current plan, not a predicted map.
        draw.line([project(p) for p in planned], fill=(255, 201, 75), width=1)
    for p in _points(frame.frontiers):
        px, py = project(p)
        draw.ellipse((px-1, py-1, px+1, py+1), fill=(123, 231, 126))
    for p, color, radius in ((history.start, (239, 243, 247), 2),
                              (history.goal, (255, 77, 90), 4),
                              (frame.robot, (64, 155, 255), 4)):
        px, py = project(p)
        draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=color)
    if compact:
        y = map_y+map_size+5
        compact_text(y, 'Observed {:.1f}%  S{}'.format(frame.coverage*100, frame.step))
        compact_text(y+16, 'Path {:.5g} cells'.format(frame.path_length))
        return np.asarray(canvas).copy()
    y = map_y + map_size + 7
    draw.text((margin, y), 'Observed grid: {:.1f}%   Step: {}'.format(
        frame.coverage*100, frame.step), fill=FOREGROUND, font=font)
    y += 16
    draw.text((margin, y), 'Robot ({:.1f}, {:.1f})  Path {:.1f}'.format(
        *np.asarray(frame.robot)[:2], frame.path_length), fill=FOREGROUND, font=font)
    y += 16
    draw.text((margin, y), 'Count heatmap  |  Gold: current plan',
              fill=(143, 172, 191), font=font)
    y += 20
    bottom = height-16
    draw.line((margin, y, margin, bottom, width-margin, bottom),
              fill=(65, 84, 103), width=1)
    prefix = history.frames[:index+1]
    points = [(margin + j*(width-2*margin)/max(1, len(prefix)-1),
               bottom - np.clip(float(f.coverage), 0., 1.)*max(1, bottom-y))
              for j, f in enumerate(prefix)]
    if len(points) > 1:
        draw.line(points, fill=(69, 220, 191), width=2)
    else:
        px, py = points[0]
        draw.ellipse((px-1, py-1, px+1, py+1), fill=(69, 220, 191))
    return np.asarray(canvas).copy()


class ExplorationDashboard:
    """A nonblocking Matplotlib history viewer.

    The caller owns the simulation loop and calls poll(). Setting ``live=False``
    by scrubbing or playing lets the caller pause simulation and replay its 3D
    display at ``index``. Neither replay nor clicking mutates navigation state.
    """

    def __init__(self, history, interactive=True):
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.widgets import Button, Slider, SpanSelector

        self.history = history
        self.analysis = ReplayAnalysis(history)
        self.index = _index(history, None)
        self.live = True
        # A 3D renderer can hold the panel at its last fully presented snapshot
        # while interpolating towards a newly recorded simulation frame.
        self.live_index = None
        self.playing = False
        self.playback_speed = 1.0
        self.playback_step_rate = 8.0
        self.robot_view_enabled = True
        self.closed = False
        self.interactive = bool(interactive)
        self.view = 'count'
        self.selected_cell = None
        self.last_inspection = None
        self.selected_range = None
        self.last_range_summary = None
        self.range_figure = None
        self._range_row = 0
        self._setting_range_slider = False
        self.stage_artists = []
        self._stage_key = None
        self._range_summary_key = None
        self._range_display_key = None
        self._last_tick = time.monotonic()
        self.refresh_interval = .2  # Data-heavy panel, independent of 3D animation FPS.
        self._last_draw = -float('inf')
        self._shown_key = None
        self._setting_slider = False
        self._plot_count = 0
        self._plot_points = np.empty((64, 2), dtype=float)
        self._plot_steps = np.empty(64, dtype=np.int64)
        self._plot_coverage = np.empty(64, dtype=float)
        self.figure = plt.figure(figsize=(13., 8.5), facecolor=BACKGROUND)
        manager = self.figure.canvas.manager
        if hasattr(manager, 'set_window_title'):
            manager.set_window_title('Exploration | map, observations and replay')
        self.map_axes = self.figure.add_axes([.035, .30, .56, .65])
        self.chart_axes = self.figure.add_axes([.68, .675, .265, .195])
        self.ratio_axes = self.chart_axes.twinx()
        for axes in (self.map_axes, self.chart_axes, self.ratio_axes):
            axes.set_facecolor(BACKGROUND)
            axes.tick_params(colors='#93acbd', labelsize=8)
            for spine in axes.spines.values():
                spine.set_color('#3b5369')
        frame = history.frames[self.index]
        rows, cols = frame.grid.shape
        self.map_image = self.map_axes.imshow(_colors(frame), origin='lower',
                                             interpolation='nearest',
                                             extent=(-.5, cols-.5, -.5, rows-.5))
        self.map_axes.set_xlim(-.5, cols-.5)
        self.map_axes.set_ylim(-.5, rows-.5)
        self.map_axes.set_aspect('equal')
        self.trajectory_artist = LineCollection([], linewidths=1.7, zorder=4)
        self.map_axes.add_collection(self.trajectory_artist)
        self.plan_artist, = self.map_axes.plot([], [], '--', color='#ffcb4b',
                                              linewidth=1.5, zorder=5)
        self.frontier_artist = self.map_axes.scatter([], [], s=10, c='#7be77e',
                                                     zorder=3)
        self.robot_artist = self.map_axes.scatter([], [], s=110, c='#409bff',
                                                  edgecolors='white', zorder=7)
        self.target_artist = self.map_axes.scatter([], [], s=65, marker='D',
                                                   c='#ffcb4b', zorder=6)
        self.map_axes.scatter(*history.goal, c='#ff4d5a', s=100, marker='*',
                              edgecolors='white', zorder=6)
        self.map_axes.scatter(*history.start, c='white', s=32, marker='s', zorder=6)
        self.chart_line, = self.chart_axes.plot([], [], color='#45dcbf', lw=1.7)
        self.ratio_line, = self.ratio_axes.plot([], [], color='#ffcb4b', lw=1.5)
        self.chart_axes.set_ylim(0, 100)
        self.chart_axes.set_xlabel('Recorded step', color=FOREGROUND, fontsize=8)
        self.chart_axes.set_ylabel('Observed grid (%)', color=FOREGROUND, fontsize=8)
        self.chart_axes.grid(alpha=.13)
        self.ratio_axes.set_ylabel('Actual / reference', color='#ffcb4b', fontsize=8)
        self.ratio_axes.tick_params(axis='y', colors='#ffcb4b')
        # Put selection handling on the upper twin axes so dragging works on
        # the chart even when Matplotlib routes pointer events to that axes.
        self.range_selector = SpanSelector(
            self.ratio_axes, self._on_range_select, 'horizontal',
            useblit=False, props=dict(facecolor='#759bca', alpha=.24),
            interactive=True, drag_from_anywhere=True)
        self.comparison_text = self.figure.text(.64, .975, '', va='top',
                                                color='#edcc7c', fontsize=8,
                                                linespacing=1.25)
        self.range_hint = self.figure.text(.64, .625,
            'Drag across the chart to inspect a recorded interval.',
            va='top', color='#aac2d2', fontsize=8)
        self.summary_text = self.figure.text(.64, .58, '', va='top',
                                             color=FOREGROUND, fontsize=10,
                                             linespacing=1.35)
        self.reference_text = self.figure.text(.64, .445, '', va='top',
                                               color='#edcc7c', fontsize=9,
                                               linespacing=1.3)
        self.inspection_text = self.figure.text(.64, .36, 'Click a cell to inspect\nits recorded sensor observation.',
                                                va='top', color='#aac2d2',
                                                fontsize=9, linespacing=1.5)
        self.legend_text = self.figure.text(.07, .235, '', color='#aac2d2',
                                            fontsize=9, va='top', linespacing=1.6)
        slider_axes = self.figure.add_axes([.12, .13, .79, .032], facecolor='#25374a')
        self.slider = Slider(slider_axes, 'Frame', 0, max(1, len(history.frames)-1),
                             valinit=self.index, valstep=1, color='#40bdb2')
        self.slider.label.set_color(FOREGROUND)
        self.slider.valtext.set_color(FOREGROUND)
        self.slider.on_changed(self._on_slider)
        self.live_button = Button(self.figure.add_axes([.075, .04, .075, .048]),
                                  'Live', color='#b5d9e9', hovercolor='#e3f4fd')
        self.play_button = Button(self.figure.add_axes([.16, .04, .075, .048]),
                                  'Play', color='#b5d9e9', hovercolor='#e3f4fd')
        self.prev_button = Button(self.figure.add_axes([.245, .04, .065, .048]),
                                  'Prev', color='#b5d9e9', hovercolor='#e3f4fd')
        self.next_button = Button(self.figure.add_axes([.32, .04, .065, .048]),
                                  'Next', color='#b5d9e9', hovercolor='#e3f4fd')
        self.speed_button = Button(self.figure.add_axes([.395, .04, .09, .048]),
                                   'Speed: 1x', color='#b5d9e9', hovercolor='#e3f4fd')
        self.robot_view_button = Button(self.figure.add_axes([.495, .04, .16, .048]),
                                        'Robot view: on', color='#b5d9e9', hovercolor='#e3f4fd')
        self.follow_button = self.robot_view_button  # legacy UI reference
        self.heat_button = Button(self.figure.add_axes([.665, .04, .27, .048]),
                                  'Heatmap: observations', color='#b5d9e9',
                                  hovercolor='#e3f4fd')
        self.live_button.on_clicked(self._on_live)
        self.play_button.on_clicked(self._on_play)
        self.prev_button.on_clicked(self._on_previous)
        self.next_button.on_clicked(self._on_next)
        self.speed_button.on_clicked(self._on_speed)
        self.robot_view_button.on_clicked(self._on_robot_view)
        self.heat_button.on_clicked(self._on_heat)
        self.figure.canvas.mpl_connect('button_press_event', self._on_click)
        self.figure.canvas.mpl_connect('close_event', self._on_close)
        self.update()
        if self.interactive:
            plt.show(block=False)

    def _on_slider(self, value):
        if self._setting_slider:
            return
        self.live = False
        self.playing = False
        self.index = _index(self.history, int(value))
        self.play_button.label.set_text('Play')
        self.update(self.index)

    def _on_live(self, _event=None):
        self.live = True
        self.playing = False
        self.play_button.label.set_text('Play')
        self.update()

    def _on_play(self, _event=None):
        self.live = False
        self.playing = not self.playing
        if self.playing and self.index == len(self.history.frames)-1:
            self.index = 0
        self._last_tick = time.monotonic()
        self.play_button.label.set_text('Pause' if self.playing else 'Play')
        self.update(self.index)

    def _on_heat(self, _event=None):
        views = ('count', 'confidence', 'freshness')
        self.view = views[(views.index(self.view)+1) % len(views)]
        labels = {'count': 'observations', 'confidence': 'map confidence',
                  'freshness': 'visit freshness'}
        self.heat_button.label.set_text('Heatmap: '+labels[self.view])
        self.update(self.index)

    def _step_frame(self, delta):
        self.live = False
        self.playing = False
        self.play_button.label.set_text('Play')
        self.index = _index(self.history, self.index+delta)
        self.update(self.index)

    def _on_previous(self, _event=None):
        self._step_frame(-1)

    def _on_next(self, _event=None):
        self._step_frame(1)

    def _on_speed(self, _event=None):
        speeds = (1., 2., 4.)
        self.playback_speed = speeds[(speeds.index(self.playback_speed)+1) % 3]
        self.speed_button.label.set_text('Speed: {:g}x'.format(self.playback_speed))
        self._last_tick = time.monotonic()
        self.update(self.index)

    @property
    def robot_view_enabled(self):
        """Visibility of the robot-view inset; never moves the main camera."""
        return self._robot_view_enabled

    @robot_view_enabled.setter
    def robot_view_enabled(self, value):
        enabled = bool(value)
        if getattr(self, '_robot_view_enabled', None) == enabled:
            return
        self._robot_view_enabled = enabled
        if hasattr(self, 'robot_view_button'):
            self.robot_view_button.label.set_text('Robot view: '+('on' if enabled else 'off'))
        self._shown_key = None

    @property
    def follow_robot(self):
        """Compatibility alias for inset visibility, not main-camera tracking."""
        return self.robot_view_enabled

    @follow_robot.setter
    def follow_robot(self, value):
        self.robot_view_enabled = value

    def _on_robot_view(self, _event=None):
        self.robot_view_enabled = not self.robot_view_enabled
        self.update(self.index)

    def _on_follow(self, _event=None):
        self._on_robot_view(_event)

    def _toggle_follow(self, _event=None):
        self._on_robot_view(_event)

    def _on_range_select(self, first_step, last_step):
        """Map a chart interval to currently visible history, never the future."""
        if not np.all(np.isfinite([first_step, last_step])):
            return
        lower, upper = sorted((float(first_step), float(last_step)))
        steps = np.asarray([frame.step for frame in self.history.frames[:self.index+1]])
        first = int(np.clip(np.searchsorted(steps, lower, side='left'), 0, self.index))
        last = int(np.clip(np.searchsorted(steps, upper, side='right')-1, first, self.index))
        self.select_range(first, last)

    def select_range(self, first, last):
        """Open or update one reusable interval detail window."""
        lower, upper = sorted((int(first), int(last)))
        self.selected_range = (int(np.clip(lower, 0, self.index)),
                               int(np.clip(upper, 0, self.index)))
        self._range_row = 0
        self._ensure_range_window()
        self._update_range_details()

    def _ensure_range_window(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider

        if self.range_figure is not None and plt.fignum_exists(self.range_figure.number):
            return
        self._range_display_key = None
        self.range_figure = plt.figure(figsize=(9., 6.4), facecolor=BACKGROUND)
        manager = self.range_figure.canvas.manager
        if hasattr(manager, 'set_window_title'):
            manager.set_window_title('Exploration | selected interval evidence')
        self.range_summary_text = self.range_figure.text(
            .06, .95, '', va='top', color=FOREGROUND, fontsize=10, linespacing=1.4)
        self.range_observation_text = self.range_figure.text(
            .06, .64, '', va='top', color='#aac2d2', fontsize=9,
            fontfamily='monospace', linespacing=1.3)
        self.range_slider = Slider(
            self.range_figure.add_axes([.14, .08, .72, .035], facecolor='#25374a'),
            'Row', 0, 1, valinit=0, valstep=1, color='#40bdb2')
        self.range_slider.label.set_color(FOREGROUND)
        self.range_slider.valtext.set_color(FOREGROUND)
        self.range_slider.on_changed(self._on_range_row)
        self.range_figure.canvas.mpl_connect('close_event', self._on_range_close)
        if self.interactive:
            plt.show(block=False)

    def _on_range_close(self, _event=None):
        self.range_figure = None
        self._range_display_key = None

    def _on_range_row(self, value):
        if self._setting_range_slider:
            return
        self._range_row = int(value)
        self._update_range_details()

    def _update_range_details(self):
        if self.selected_range is None or self.range_figure is None:
            return
        first, last = (min(value, self.index) for value in self.selected_range)
        summary_key = (first, last, self.selected_cell)
        if summary_key != self._range_summary_key:
            self.last_range_summary = self.analysis.range_summary(
                first, last, cell=self.selected_cell)
            self._range_summary_key = summary_key
        summary = self.last_range_summary
        display_key = (summary_key, self._range_row)
        if display_key == self._range_display_key:
            return
        self._range_display_key = display_key
        changes = summary['stage_changes']
        change_text = ', '.join('S{}->S{} @{}'.format(
            change['from_stage'], change['to_stage'], change['step'])
            for change in changes[:4]) or 'none'
        if len(changes) > 4:
            change_text += ' (+{} more)'.format(len(changes)-4)
        self.range_summary_text.set_text(
            'Recorded steps {} to {} | {} frames\n'
            'Travelled {:.3f} cells | Elapsed {:.2f} s\n'
            'Newly observed cells: {} | Scan frames: {} | Recorded scan entries: {}\n'
            'Stage changes: {}\n'
            'Observations below are actual sensor records in this interval.'.format(
                *summary['steps'], summary['frame_count'], summary['path_length_delta'],
                summary['elapsed_delta'], summary['newly_known_cells'],
                summary['scan_frame_count'], summary['observation_count'], change_text))
        observations = summary['selected_cell_observations']
        end = max(1, len(observations)-14)
        self._range_row = int(np.clip(self._range_row, 0, max(0, len(observations)-14)))
        self.range_slider.valmax = end
        self.range_slider.ax.set_xlim(0, end)
        self._setting_range_slider = True
        original_drawon = self.range_slider.drawon
        self.range_slider.drawon = False
        try:
            if self.range_slider.val != self._range_row:
                self.range_slider.set_val(self._range_row)
        finally:
            self.range_slider.drawon = original_drawon
            self._setting_range_slider = False
        if self.selected_cell is None:
            text = 'Click a map cell to inspect its sensor records\nwithin the selected interval.'
        else:
            text = 'Cell ({}, {}) | {} sensor records\n'.format(
                *self.selected_cell, len(observations))
            text += ' STEP      ROBOT (x, y)             MEASUREMENT\n'
            for observation in observations[self._range_row:self._range_row+14]:
                x, y = observation['robot'][:2]
                text += '{:>5}      ({:>7.2f}, {:>7.2f})     {} ({})\n'.format(
                    observation['step'], x, y,
                    'free' if observation['value'] == 0 else 'obstacle', observation['value'])
            if not observations:
                text += 'No observation of this cell in this interval.\n'
            elif len(observations) > 14:
                text += 'Use Row to browse all recorded observations.'
        self.range_observation_text.set_text(text)
        self.range_figure.canvas.draw_idle()

    def _update_chart_analysis(self):
        comparison = self.analysis.path_comparison(self.index)
        self.path_comparison = comparison
        steps = np.asarray(comparison['steps'])
        ratios = np.asarray(comparison['ratios'], dtype=float)
        available = len(steps) == len(ratios) and np.any(np.isfinite(ratios))
        if available:
            self.ratio_line.set_data(steps, ratios)
            self.ratio_axes.set_ylim(0., max(1.05, float(np.nanmax(ratios))*1.1))
            self.ratio_axes.set_ylabel('Actual / reference', color='#ffcb4b', fontsize=8)
            self.ratio_axes.tick_params(axis='y', labelright=True)
        else:
            self.ratio_line.set_data([], [])
            self.ratio_axes.set_ylim(0., 1.)
            self.ratio_axes.set_ylabel('Path ratio: N/A', color='#ffcb4b', fontsize=8)
            self.ratio_axes.tick_params(axis='y', labelright=False)
        description = comparison['label']+'\n'+comparison['note']
        self.comparison_text.set_text('\n'.join(
            textwrap.fill(line, width=74) for line in description.splitlines()))
        def number(value, decimals=1):
            return 'N/A' if value is None else '{:.{}f}'.format(value, decimals)
        current_ratio = float(ratios[-1]) if available and np.isfinite(ratios[-1]) else None
        final_ratio = comparison['final_ratio'] if comparison['comparable'] else None
        self.reference_text.set_text(
            'Reference: {} cells | Lower bound: {}\n'
            'Cumulative actual / reference: {} (raw)\n'
            'Final comparable ratio: {}'.format(
                number(comparison['reference_length']), number(comparison['lower_bound']),
                number(current_ratio, 3), number(final_ratio, 3)))
        left, right = self.chart_axes.get_xlim()
        changes = self.analysis.stage_changes(self.index)
        stage_key = tuple((change['step'], change['from_stage'], change['to_stage'],
                           change['step'] < left + .1*(right-left)) for change in changes)
        if stage_key == self._stage_key:
            return
        self._stage_key = stage_key
        for artist in self.stage_artists:
            artist.remove()
        self.stage_artists = []
        for change in changes:
            line = self.chart_axes.axvline(change['step'], color='#8296c4',
                                          lw=.8, linestyle=':', alpha=.85)
            near_left = change['step'] < left + .1*(right-left)
            # Keep the event line at its recorded step; offset only its label
            # into the plot so an early transition is not clipped at the axis.
            label = self.chart_axes.annotate(
                'S{}->S{}'.format(change['from_stage'], change['to_stage']),
                xy=(change['step'], .95), xycoords=self.chart_axes.get_xaxis_transform(),
                xytext=(3 if near_left else -3, 0), textcoords='offset points', rotation=90,
                va='top', ha='left' if near_left else 'right',
                color='#b7c8e9', fontsize=7, clip_on=True)
            self.stage_artists.extend((line, label))

    def inspect_cell(self, x, y, index=None):
        """Cell evidence at this frame; a later scan can never fill an old gap."""
        index = self.index if index is None else _index(self.history, index)
        frame = self.history.frames[index]
        x, y = int(x), int(y)
        if not (0 <= y < frame.grid.shape[0] and 0 <= x < frame.grid.shape[1]):
            return {'cell': (x, y), 'known': False, 'outside': True,
                    'last_observation': None}
        known = bool(frame.grid[y, x] != -1)
        result = {'cell': (x, y), 'known': known, 'value': int(frame.grid[y, x]),
                  'count': int(frame.observation_count[y, x]),
                  'confidence': float(frame.confidence[y, x]),
                  'last_observation': None}
        if known:
            for previous in reversed(self.history.frames[:index+1]):
                scan = np.asarray(previous.scan)
                if not scan.size:
                    continue
                match = scan[(scan[:, 0] == x) & (scan[:, 1] == y)]
                if len(match):
                    result['last_observation'] = {
                        'value': int(match[-1, 2]), 'step': int(previous.step),
                        'robot': np.asarray(previous.robot, dtype=float).copy()}
                    break
        return result

    def _on_click(self, event):
        if event.inaxes is not self.map_axes or event.xdata is None or event.ydata is None:
            return
        if getattr(event, 'button', 1) != 1:
            return
        toolbar = getattr(self.figure.canvas, 'toolbar', None)
        if toolbar is not None and toolbar.mode:
            return
        # Cell centers are integers, with the same rounding as the grid model.
        x, y = int(np.rint(event.xdata)), int(np.rint(event.ydata))
        if not (0 <= y < self.history.size and 0 <= x < self.history.size):
            return
        self.selected_cell = (x, y)
        self._shown_key = None
        self.update(self.index)

    def _inspect_text(self):
        if self.selected_cell is None:
            return
        info = self.inspect_cell(*self.selected_cell)
        self.last_inspection = info
        text = 'Cell ({}, {})\n'.format(*info['cell'])
        if not info['known']:
            text += 'Not observed at this frame.\nNo sensor snapshot available.'
        else:
            text += '{} | {} observations\nMap confidence: {:.3f}\n'.format(
                'Free' if info['value'] == 0 else 'Obstacle', info['count'],
                info['confidence'])
            observed = info['last_observation']
            if observed is None:
                text += 'No scan record in saved history.'
            else:
                text += 'Latest scan: step {}, value {}\nRobot: ({:.2f}, {:.2f})'.format(
                    observed['step'], observed['value'], *observed['robot'][:2])
        self.inspection_text.set_text(text)

    def _plot_prefix(self, index):
        """Append immutable history once; backward seeks only take a prefix."""
        count = index+1
        if count > len(self._plot_points):
            capacity = max(count, 2*len(self._plot_points))
            for name in ('_plot_points', '_plot_steps', '_plot_coverage'):
                before = getattr(self, name)
                after = np.empty((capacity,)+before.shape[1:], dtype=before.dtype)
                after[:self._plot_count] = before[:self._plot_count]
                setattr(self, name, after)
        for i in range(self._plot_count, count):
            frame = self.history.frames[i]
            self._plot_points[i] = frame.robot
            self._plot_steps[i] = frame.step
            self._plot_coverage[i] = frame.coverage*100
        self._plot_count = max(self._plot_count, count)
        return (self._plot_points[:count], self._plot_steps[:count],
                self._plot_coverage[:count])

    def update(self, index=None, *, force=False):
        if self.closed:
            return
        if index is not None:
            self.index = _index(self.history, index)
        elif self.live:
            self.index = _index(self.history, self.live_index)
        else:
            self.index = _index(self.history, self.index)
        end = max(1, len(self.history.frames)-1)
        if self.slider.valmax != end:
            self.slider.valmax = end
            self.slider.ax.set_xlim(0, end)
        # Offline reference metrics arrive after the last recorded frame; they
        # must refresh the same frame instead of waiting for a slider movement.
        key = (self.index, self.view, self.live, self.playing, self.selected_cell,
               self.playback_speed, self.robot_view_enabled,
               repr(getattr(self.history, 'analysis', {})))
        if key == self._shown_key:
            return
        now = time.monotonic()
        frame = self.history.frames[self.index]
        terminal = frame.target is None and frame.mode in ('navigate', 'return')
        same_controls = self._shown_key is not None and key[1:] == self._shown_key[1:]
        backwards = self._shown_key is not None and self.index < self._shown_key[0]
        if (index is None and not force and (self.live or self.playing) and
                same_controls and not terminal and not backwards and
                now-self._last_draw < self.refresh_interval):
            # Index and input events keep advancing; only this expensive 2D
            # panel waits. Explicit seeks and changed controls are immediate.
            return
        self._last_draw = now
        self._shown_key = key
        ages = self.analysis.freshness(self.index) if self.view == 'freshness' else None
        self.map_image.set_data(_colors(frame, self.view, ages))
        trajectory, steps, coverages = self._plot_prefix(self.index)
        segments = np.stack((trajectory[:-1], trajectory[1:]), axis=1)
        self.trajectory_artist.set_segments(segments)
        self.trajectory_artist.set_colors(_trajectory_colors(len(segments)))
        planned = _points(frame.planned_path)
        self.plan_artist.set_data(planned[:, 0], planned[:, 1])
        self.frontier_artist.set_offsets(_points(frame.frontiers))
        self.robot_artist.set_offsets(_points(frame.robot))
        self.target_artist.set_offsets(_points(frame.target))
        self.chart_line.set_data(steps, coverages)
        self.chart_axes.set_xlim(0, max(1, int(frame.step)))
        self._update_chart_analysis()
        state = 'LIVE' if self.live else ('PLAYBACK' if self.playing else 'REPLAY / PAUSED')
        self.map_axes.set_title(state+'  |  '+str(frame.mode), color=FOREGROUND, fontsize=11)
        self.summary_text.set_text(
            'Observed grid: {:.1f}%\nStep: {}  |  Stage: {}\nRobot: ({:.1f}, {:.1f})\n'
            'Goal: ({:.1f}, {:.1f})\nActual path: {:.1f} cells\nElapsed: {:.1f} s'.format(
                frame.coverage*100, frame.step, frame.stage, *np.asarray(frame.robot)[:2],
                *np.asarray(self.history.goal)[:2], frame.path_length, frame.elapsed))
        if self.view == 'confidence':
            scale = 'map confidence 0 -> 1 (not localization uncertainty)'
        elif self.view == 'freshness':
            scale = 'visit age in steps: brighter = recent; gray = known, never visited'
        else:
            scale = 'observation count 0 -> {} (log color scale)'.format(
                int(np.asarray(frame.observation_count).max()))
        self.legend_text.set_text('Heatmap: '+scale+'\nCyan: actual trace (newer = brighter)'
                                   '   Gold: current plan   Green: frontier')
        self._inspect_text()
        self._update_range_details()
        self._setting_slider = True
        original_drawon = self.slider.drawon
        self.slider.drawon = False
        try:
            if self.slider.val != self.index:
                self.slider.set_val(self.index)
        finally:
            self.slider.drawon = original_drawon
            self._setting_slider = False
        self.figure.canvas.draw_idle()

    def poll(self, advance=True):
        if self.closed:
            return
        self.figure.canvas.flush_events()
        if self.closed:
            return
        now = time.monotonic()
        if self.playing and advance:
            if now-self._last_tick >= 1/(self.playback_step_rate*self.playback_speed):
                # Do not skip snapshots to catch up after a slow 3D animation.
                self.index = min(len(self.history.frames)-1, self.index+1)
                self._last_tick = now
                if self.index >= len(self.history.frames)-1:
                    self.playing = False
                    self.play_button.label.set_text('Play')
        self.update()

    def _on_close(self, _event=None):
        self.closed = True
        self.playing = False
        if self.range_figure is not None:
            import matplotlib.pyplot as plt
            plt.close(self.range_figure)
            self.range_figure = None

    def close(self):
        import matplotlib.pyplot as plt
        self._on_close()
        plt.close(self.figure)
