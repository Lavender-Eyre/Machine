"""Compact inset layout and titles for a belief-only robot camera.

This module only composes pixels and positions panels. Camera poses and scene
rendering belong to the viewer; no environment, renderer or GUI is imported.
Coordinates returned by ``inset_layout`` use a top-left image origin.
"""

import math

import numpy as np


MARGIN = 12
TITLE_HEIGHT = 36
MAX_INSET_AREA = .28


def _dimension(value, name):
    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a nonnegative integer') from exc
    if isinstance(value, (bool, np.bool_)) or converted != value or converted < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return converted


def _robot_height(width):
    return int(round(width * 9 / 16)) + TITLE_HEIGHT


def inset_layout(width, height, show_map=True, show_robot=True, has_history=True):
    """Return visible ``map``/``robot`` rectangles as (left, top, width, height).

    Full-size panels are a 180x220 mini-map and up to a 320-pixel-wide robot
    view, with a 16:9 picture plus a 36-pixel title. Smaller windows first use
    a 120x160 map; if both panels cannot fit, the robot view takes priority.
    The total inset area is capped at 28% of the viewport so it remains a 3D
    scene, rather than a dashboard covered with overlays. Tiny windows disable
    the robot view entirely. Lack of history only disables the mini-map.
    """
    width, height = _dimension(width, 'width'), _dimension(height, 'height')
    usable_width, usable_height = width - 2 * MARGIN, height - 2 * MARGIN
    area_budget = int(width * height * MAX_INSET_AREA)
    result = {}
    robot_size = None
    if show_robot and width >= 200 and height >= 180:
        target = min(320, max(280, width // 4))
        # Solve w * (9/16 * w + title_height) <= area_budget. The small
        # correction loop handles the integral 16:9 picture height exactly.
        area_width = int((-TITLE_HEIGHT + math.sqrt(
            TITLE_HEIGHT ** 2 + 4 * (9 / 16) * area_budget)) / (2 * (9 / 16)))
        height_width = int((usable_height - TITLE_HEIGHT) * 16 / 9)
        robot_width = min(target, usable_width, height_width, area_width)
        while robot_width > 0 and robot_width * _robot_height(robot_width) > area_budget:
            robot_width -= 1
        if robot_width > 0:
            robot_size = (robot_width, _robot_height(robot_width))

    map_size = None
    if show_map and has_history and usable_width >= 120 and usable_height >= 160:
        normal_width = min(180, max(120, width // 6))
        candidates = [(normal_width, normal_width + 40), (120, 160)]
        for map_width, map_height in candidates:
            if map_width > usable_width or map_height > usable_height:
                continue
            total_height = map_height
            total_area = map_width * map_height
            if robot_size is not None:
                total_height += MARGIN + robot_size[1]
                total_area += robot_size[0] * robot_size[1]
            if total_height <= usable_height and total_area <= area_budget:
                map_size = (map_width, map_height)
                break

    top = MARGIN
    if map_size is not None:
        result['map'] = (width - MARGIN - map_size[0], top, *map_size)
        top += map_size[1] + MARGIN
    if robot_size is not None:
        result['robot'] = (width - MARGIN - robot_size[0], top, *robot_size)
    return result


def decorate_robot_view(rgb, step=None, reviewing=False):
    """Prepend a 36-pixel, two-line robot-camera title without changing pixels.

    The displayed image must already be rendered from the selected frame's
    known map. ``reviewing`` determines LIVE/REPLAY even when replaying the last
    recorded frame. This is a simulated view, not a new sensor measurement.
    """
    from PIL import Image, ImageDraw, ImageFont

    pixels = np.asarray(rgb)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 1:
        raise ValueError('rgb must be a nonempty H x W x 3 image')
    if pixels.dtype != np.uint8:
        raise ValueError('rgb must contain uint8 pixels')
    if step is not None:
        step = _dimension(step, 'step')
    height, width = pixels.shape[:2]
    canvas = Image.new('RGB', (width, height + TITLE_HEIGHT), (13, 23, 35))
    canvas.paste(Image.fromarray(pixels), (0, TITLE_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    draw.line((0, TITLE_HEIGHT - 1, width - 1, TITLE_HEIGHT - 1),
              fill=(63, 118, 142))
    font = ImageFont.load_default()
    padding = min(8, max(1, width // 16))

    def line(text, top, color):
        left, upper, right, lower = draw.textbbox((0, 0), text, font=font)
        raster = Image.new('RGBA', (max(1, right - left), max(1, lower - upper)))
        ImageDraw.Draw(raster).text((-left, -upper), text, font=font, fill=color)
        available = max(1, width - 2 * padding)
        factor = min(1., available / raster.width, 12 / raster.height)
        if factor < 1.:
            resampling = getattr(Image, 'Resampling', Image).LANCZOS
            raster = raster.resize((max(1, int(raster.width * factor)),
                                    max(1, int(raster.height * factor))), resampling)
        canvas.paste(raster, (padding, top), raster)

    line('ROBOT VIEW | ' + ('REPLAY' if reviewing else 'LIVE'), 5, (224, 239, 247))
    line('Known map | Step ' + ('--' if step is None else str(step)),
         20, (143, 179, 195))
    return np.asarray(canvas).copy()
