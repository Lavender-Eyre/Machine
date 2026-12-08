"""Deterministic, tiled display textures; no navigation state or random seeds."""
import numpy as np


def texture_pixels(kind, size=256):
    y, x = np.indices((size, size))
    u, v = x/size, y/size
    rng = np.random.default_rng(1703)
    grain = rng.normal(0., 1., (size, size))
    if kind == 'stone':
        # Staggered stone blocks, subtle veins and recessed mortar baked into
        # albedo. This remains visible in MuJoCo's fixed-function renderer.
        rows = np.floor(v*4).astype(int)
        xx = (u*4 + (rows % 2)*.5) % 1
        yy = v*4 % 1
        edge = np.minimum.reduce([xx, 1-xx, yy, 1-yy])
        blocks = .045*np.sin(np.floor(u*4 + (rows % 2)*.5)*2.3+rows*1.7)
        veins = .025*np.sin(30*u+6*np.sin(12*v))
        shade = .67 + blocks + veins + grain*.015
        shade *= np.clip(edge/.045, .50, 1.)
        rgb = shade[..., None]*np.array([.94, .98, 1.04])
    elif kind == 'metal':
        brushed = .04*np.sin(y*1.9) + .02*grain
        panel_edge = (x < 3) | (y < 3)
        shade = .57 + brushed
        shade[panel_edge] = .31
        for px, py in ((13,13), (size-13,13), (13,size-13), (size-13,size-13)):
            r = np.hypot(x-px,y-py)
            shade[r < 4] = .76
            shade[(r >= 4) & (r < 5)] = .26
        rgb = shade[..., None]*np.array([.88, .96, 1.06])
    elif kind in ('floor', 'unknown'):
        # A single tile spans a repeat; contrasting borders provide scale.
        shade = (.49 if kind == 'floor' else .16) + grain*.003
        edge = (x < 2) | (y < 2)
        shade[edge] = .43 if kind == 'floor' else .22
        rgb = shade[..., None]*np.array([.84, .99, 1.08])
    else:
        raise ValueError('Unknown texture style: '+str(kind))
    return np.uint8(np.clip(rgb, 0, 1)*255)


def trail_segments(path, max_length=1.0):
    """Split long straight segments so even a straight trail has an age fade.

    Progress is trajectory order/arc length, not inferred wall-clock time.
    No original corner or reversal is removed.
    """
    points = np.asarray(path, float).reshape(-1, 2)
    if len(points) < 2:
        return
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = max(float(distances.sum()), 1e-8)
    traversed = 0.
    for a, b, distance in zip(points, points[1:], distances):
        if distance <= 1e-8:
            continue
        count = max(1, int(np.ceil(distance/max_length)))
        for index in range(count):
            left, right = index/count, (index+1)/count
            progress = (traversed+distance*(left+right)/2)/total
            yield a+(b-a)*left, a+(b-a)*right, progress
        traversed += distance


def trail_color(progress):
    progress = float(np.clip(progress, 0, 1))
    old, new = np.array([.04, .20, .40]), np.array([.25, .98, 1.])
    return (* (old + (new-old)*progress**1.5), 1.)
