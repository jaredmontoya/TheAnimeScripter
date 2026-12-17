"""Find a narrow moving part by its fill and a second colour at its tip.

Neither the colour of the part nor that of its tip is predetermined. The
second region gives a long, otherwise ambiguous contour a direction. A
changing outline (for instance, fingers opening) need not match rigidly.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Link:
    root: np.ndarray
    tip: np.ndarray
    axis: np.ndarray
    length: float
    area: int
    tipArea: int
    colour: np.ndarray
    tipColour: np.ndarray
    label: int
    tipLabel: int


def _links(image):
    # A looser flatness test than the compact-shape guard: at preview
    # resolution there may be only a few unshaded pixels at a narrow tip.
    smooth = cv2.GaussianBlur(image, (3, 3), 0.65)
    spread = cv2.dilate(smooth, None) - cv2.erode(smooth, None)
    flat = (spread.max(2) < 31).astype(np.uint8)
    _, labels, boxes, centres = cv2.connectedComponentsWithStats(flat, connectivity=4)
    x, y, w, h, area = boxes.T
    inside = (x > 0) & (y > 0) & (x + w < image.shape[1]) & (y + h < image.shape[0])
    tips = inside & (area >= 10) & (area < 1500) & (area > 0.2 * w * h)
    tips &= np.minimum(w, h) >= 3
    bodies = inside & (area >= 160) & (area <= 3600) & (area > 0.13 * w * h)
    bodies &= (np.maximum(w, h) > 24) & (np.maximum(w, h) < 132)
    indices = np.flatnonzero(bodies)
    # A busy shot with hundreds of plausible parts isn't a reliable place
    # to infer identities. Also bound the pairwise cost matrix below.
    if len(indices) > 128:
        return [], labels
    colours = {}

    def rect(i):
        return np.s_[y[i] : y[i] + h[i], x[i] : x[i] + w[i]]

    def colour(i):
        if i not in colours:
            roi = rect(i)
            pixels = image[roi][labels[roi] == i]
            colours[i] = pixels.mean(0) if pixels.std(0).max() < 13 else None
        return colours[i]

    parts = []
    for i in indices:
        if colour(i) is None:
            continue
        points = np.argwhere(labels[rect(i)] == i)[:, ::-1] + [x[i], y[i]] - centres[i]
        variance, axes = np.linalg.eigh(points.T @ points)
        if variance[1] < variance[0] * 1.8**2:
            continue
        axis = axes[:, 1]
        projection = points @ axis
        lo, hi = projection.min(), projection.max()
        length = hi - lo
        if length < 26 or not 3.5 < area[i] / length < 32:
            continue

        # Look just beyond either end of the long axis, not alongside it.
        across, along = ((centres - centres[i]) @ axes).T
        beyond = np.where(along > 0, along - hi, lo - along)
        close = tips & (area < area[i] * 1.5) & (area >= area[i] * 0.016)
        close &= (beyond > 0) & (beyond < length * 0.56 + 3)
        close &= np.abs(across) < length * 0.32 + 2
        for j in np.flatnonzero(close):
            if colour(j) is None or np.linalg.norm(colour(i) - colour(j)) < 24:
                continue
            root = centres[i] + axis * (lo if along[j] > 0 else hi)
            direction = centres[j] - root
            span = np.linalg.norm(direction)
            parts.append(
                Link(
                    root,
                    centres[j],
                    direction / span,
                    span,
                    area[i],
                    area[j],
                    colour(i),
                    colour(j),
                    i,
                    j,
                )
            )
            if len(parts) > 128:
                return [], labels
    return parts, labels


def _features(parts):
    return np.array(
        [
            [
                *p.colour,
                *p.tipColour,
                *p.tip,
                *p.axis,
                np.log(p.area),
                np.log(p.tipArea),
                np.log(p.length),
                *p.root,
            ]
            for p in parts
        ]
    )


def _present(image, point, colour, area, scale):
    radius = max(6, int(np.sqrt(area) * scale))
    crop = cv2.getRectSubPix(image, (2 * radius, 2 * radius), tuple(point))
    return (np.max(np.abs(crop - colour), axis=2) < 18).sum() >= 0.45 * area


def _matches(left, right, images):
    delta = _features(left)[:, None] - _features(right)[None]
    body = np.linalg.norm(delta[:, :, :3], axis=2)
    tip = np.linalg.norm(delta[:, :, 3:6], axis=2)
    travel = np.linalg.norm(delta[:, :, 6:8], axis=2)
    turn = np.linalg.norm(delta[:, :, 8:10], axis=2)
    sizes, caps, lengths = np.abs(delta[:, :, 10:13]).transpose(2, 0, 1)
    roots = np.linalg.norm(delta[:, :, 13:], axis=2)
    cost = (
        body / 12
        + tip / 16
        + travel / 500
        + turn * 0.5
        + sizes * 0.55
        + caps * 0.25
        + lengths * 0.9
        + roots / 160
    )
    # Prefer the end that actually swings out. The opposite interpretation
    # can also be a convincing colour match on the very same sleeve.
    cost[roots > np.maximum(16, 1.03 * travel)] = np.inf
    cost[(lengths > 0.44) | (caps > 1.3) | (travel > 140)] = np.inf
    # Reject a tip that is still present in the other drawing. Without
    # this check a hand can be matched to the face of the same figure.
    limit = 2.05
    for table, parts, other in ((cost, left, images[1]), (cost.T, right, images[0])):
        for i in np.flatnonzero(table.min(1) < limit):
            p = parts[i]
            if _present(other, p.tip, p.tipColour, p.tipArea, 2.5):
                table[i] = np.inf

    reverse = cost.argmin(0)
    for i, j in enumerate(cost.argmin(1)):
        if reverse[j] != i or cost[i, j] >= limit:
            continue
        # A tie can still pass a round trip when two tips cross. Reject
        # near-ties instead of letting component scan order pick a side.
        close = cost[i, j] + 0.15
        if (cost[i] < close).sum() != 1 or (cost[:, j] < close).sum() != 1:
            continue
        a, b = left[i], right[j]
        if body[i, j] > 13 or tip[i, j] > 18 or turn[i, j] > 1.85:
            continue
        if (
            max(18, 0.45 * min(a.length, b.length))
            < travel[i, j]
            < 2.5 * max(a.length, b.length)
        ):
            yield a, b


def findLinks(images, region):
    (left, first), (right, second) = map(_links, images)
    if not left or not right:
        return
    for a, b in _matches(left, right, images):
        if region is not None and any(
            region[int(y), int(x)] < 0.95
            for x, y in (a.tip, b.tip, (a.tip + b.tip) / 2)
        ):
            continue
        yield a, b, (first, second)


def tipMissing(a, b, t, sample):
    colour = (1 - t) * a.tipColour + t * b.tipColour
    area = (1 - t) * a.tipArea + t * b.tipArea
    chord = (1 - t) * a.tip + t * b.tip
    if _present(sample, chord, colour, area, 1):
        return False
    # A model that followed the rotation may have correctly drawn the tip
    # well away from the straight line between its endpoints.
    root = (1 - t) * a.root + t * b.root
    start = np.arctan2(a.axis[1], a.axis[0])
    angle = start + t * turnAngle(a, b)
    span = (1 - t) * a.length + t * b.length
    arc = root + span * np.array([np.cos(angle), np.sin(angle)])
    return not _present(sample, arc, colour, area, 1)


def turnAngle(a, b):
    turn = np.arctan2(b.axis[1], b.axis[0]) - np.arctan2(a.axis[1], a.axis[0])
    return (turn + np.pi) % (2 * np.pi) - np.pi


def linkMatte(part, image, labels, matrix, axis, size):
    """Keep contiguous ink, stopping before a second, overlapping tip."""
    # A transverse stripe is often a cuff, collar or belt rather than a
    # free end. Moving up to the stripe would leave the rest behind.
    points = np.argwhere(labels == part.tipLabel)[:, ::-1] - part.tip
    along = points @ part.axis
    across = points @ [-part.axis[1], part.axis[0]]
    if across @ across > 1.4 * (along @ along):
        return None

    crop = cv2.warpAffine(image, matrix, (size, size))
    marks = cv2.warpAffine(labels, matrix, (size, size), flags=cv2.INTER_NEAREST)
    if not (marks == part.tipLabel).any() or not (marks == part.label).any():
        return None

    def distance(mask):
        return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)

    def grow(label, colour, radius, tolerance):
        seed = marks == label
        same = np.max(np.abs(crop - colour), axis=2) < tolerance
        flat = (same | seed).astype(np.uint8)
        _, ids = cv2.connectedComponents(flat)
        near = distance(seed) < radius
        ink = np.isin(ids, np.unique(ids[seed])) & near
        if label == part.tipLabel:
            # Thin lines can separate the end of a finger. Bridge only
            # small breaks, never flood into a neighbouring flat region.
            close = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            _, ids = cv2.connectedComponents(close)
            extended = np.isin(ids, np.unique(ids[seed])) & near
            if extended.sum() < 1.65 * ink.sum():
                ink = extended
        return ink

    # The normalized part spans half the canvas, with the tip 42% of
    # that distance past its centre. Feather only the root into the body.
    yy, xx = np.mgrid[:size, :size] - size // 2
    u, v = axis
    along = xx * u + yy * v
    across = np.abs(-xx * v + yy * u)
    stem = grow(part.label, part.colour, 7, 30) & (along < 29)
    tip = grow(part.tipLabel, part.tipColour, 27, 38) & (along > 8) & (across < 30)
    counts = np.bincount(marks.ravel())
    others = (marks != 0) & (marks != part.tipLabel) & (marks != part.label)
    others &= counts[marks] > counts[part.tipLabel] * 0.6
    others &= np.max(np.abs(crop - part.tipColour), axis=2) < 15
    others &= along < 26
    tip &= distance(marks == part.tipLabel) < distance(others) + 3
    # Bridge the outline or cuff between the two fills.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    joined = cv2.morphologyEx((stem | tip).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    centre = size // 2
    start = tuple((centre + 5 * axis).astype(int))
    end = tuple((centre + 27 * axis).astype(int))
    cv2.line(joined, start, end, 1, 10)
    ink = cv2.dilate(joined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fade = np.clip((along + 44) / 13, 0, 1)
    return cv2.GaussianBlur((ink * fade).astype(np.float32), (5, 5), 0.85)


@dataclass
class _Joint:
    centre: np.ndarray
    tip: np.ndarray
    colour: np.ndarray
    band: int
    label: int
    area: int


def _neighbours(image, part, labels):
    """Look for a second tip with the same fills separated by a narrow band."""
    x, y = np.rint(part.tip).astype(int)
    r = round(part.length * 1.6)
    origin = np.maximum([0, 0], [x - r, y - r])
    rect = np.s_[origin[1] : y + r, origin[0] : x + r]
    rgb, ids = image[rect], labels[rect]
    similar = np.max(np.abs(rgb - part.tipColour), axis=2) < 14
    candidates, sizes = np.unique(ids[similar], return_counts=True)
    for j in candidates[(sizes >= 24) & (sizes < 3 * part.tipArea)]:
        if j == 0 or j == part.tipLabel:
            continue
        pixels = np.argwhere(ids == j)[:, ::-1]
        tip = pixels.mean(0)
        if not 16 < np.linalg.norm(tip + origin - part.tip) < r:
            continue
        tx, ty = tip.astype(int)
        nearby = ids[max(0, ty - 24) : ty + 24, max(0, tx - 24) : tx + 24]
        for i in np.unique(nearby):
            if not i or i == j:
                continue
            band = ids == i
            if not 24 <= band.sum() <= 250:
                continue
            points = np.argwhere(band)[:, ::-1]
            centre = points.mean(0)
            delta = tip - centre
            distance = np.linalg.norm(delta)
            if not 7 < distance < 25:
                continue
            variance, axes = np.linalg.eigh(np.cov(points.T))
            if (
                variance[1] < 5 * variance[0]
                or abs(axes[:, 1] @ delta) > 0.82 * distance
            ):
                continue
            # The same shaft colour must continue on the other side.
            u, v = (centre - delta * 0.72).astype(int)
            if not (0 <= u < rgb.shape[1] and 0 <= v < rgb.shape[0]):
                continue
            colour = rgb[band].mean(0)
            if np.linalg.norm(colour - part.colour) < 60:
                continue
            if np.linalg.norm(rgb[v, u] - part.colour) < 20:
                yield _Joint(centre + origin, tip + origin, colour, i, j, len(pixels))


@dataclass
class Crossing:
    first: _Joint
    second: _Joint
    source: int
    matte: np.ndarray
    tipColour: np.ndarray

    def locate(self, sample, t):
        # Pin the extra tip to a *visible* band in the generated image.
        # If both went missing or the tip is already there, don't guess.
        a, b = self.first, self.second
        point = a.centre * (1 - t) + b.centre * t
        colour = a.colour * (1 - t) + b.colour * t
        crop = cv2.getRectSubPix(sample, (41, 41), tuple(point))
        locations = np.argwhere(np.max(np.abs(crop - colour), axis=2) < 23)
        if not 20 <= len(locations) <= 300:
            return None
        centre = point + (locations.mean(0)[::-1] - 20) * 0.75
        if _present(sample, centre, self.tipColour, min(a.area, b.area), 3):
            return None
        return centre


def findCrossing(a, b, images, labels):
    """Require independent evidence for both ends of a crossing."""
    joints = [
        list(_neighbours(image, part, ids))
        for image, part, ids in zip(images, (a, b), labels, strict=True)
    ]
    if any(len(side) != 1 for side in joints):
        return None
    first, second = joints[0][0], joints[1][0]
    if np.linalg.norm(first.colour - second.colour) > 12:
        return None
    # Only use this when the two tips actually meet in one drawing.
    distances = [
        np.linalg.norm(first.tip - a.tip),
        np.linalg.norm(second.tip - b.tip),
    ]
    source = int(np.argmin(distances))
    joint = (first, second)[source]
    part = (a, b)[source]
    if min(distances) > 1.5 * (np.sqrt(part.tipArea) + np.sqrt(joint.area)):
        return None
    ids = labels[source]

    # Stop at the boundary with the other tip, even if the colours touch.
    def distance(label):
        return cv2.distanceTransform((ids != label).astype(np.uint8), cv2.DIST_L2, 3)

    local = distance(joint.label)
    same = np.max(np.abs(images[source] - part.tipColour), axis=2) < 32
    tip = same & (local < 13) & (local < distance(part.tipLabel))
    mask = (tip | (ids == joint.band)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, None, iterations=2).astype(np.float32)
    return Crossing(
        first, second, source, cv2.GaussianBlur(mask, (5, 5), 0.8), part.tipColour
    )
