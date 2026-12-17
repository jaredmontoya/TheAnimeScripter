"""Recover a small moving shape only when the interpolator lost it.

Work in the coordinate system of a matched patch of flat colour. After
registration, neighbouring ink that agrees in both drawings can travel with
it. The original model still draws the background and all unmatched motion.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.interpolate._timesteps import interpolateTimestep
from src.interpolate.cadence import _Collector
from src.interpolate.motionLinks import (
    Crossing,
    findCrossing,
    findLinks,
    linkMatte,
    tipMissing,
    turnAngle,
)

# Square registration canvas. Normalize area, not bounding box widths: those
# can change a lot as the same object rotates.
_SIZE = 128
_CENTRE = np.float32([_SIZE / 2, _SIZE / 2])
_UNIT = 28


def _preview(frame):
    h, w = frame.shape[-2:]
    scale = min(960 / max(h, w), 1.0)
    if scale < 1:
        size = (max(1, round(h * scale)), max(1, round(w * scale)))
        frame = F.interpolate(frame, size=size, mode="area")
    rgb = frame[0].permute(1, 2, 0).float() * 255
    return rgb.round_().clamp_(0, 255).byte().contiguous().cpu().numpy()


@dataclass
class _Pose:
    centre: np.ndarray
    size: float


@dataclass
class _Patch(_Pose):
    colour: np.ndarray
    aspect: float
    label: int
    rectangular: bool


def _patches(image):
    # Split on local contrast, not a global palette: the same ink may be
    # slightly different on opposite sides of a gradient or a codec block.
    smooth = cv2.GaussianBlur(image, (3, 3), 0.65)
    spread = cv2.dilate(smooth, None) - cv2.erode(smooth, None)
    flat = (spread.max(2) < 15).astype(np.uint8)
    _, labels, boxes, centres = cv2.connectedComponentsWithStats(flat, connectivity=4)
    patches = []
    for i in np.flatnonzero((boxes[:, 4] >= 64) & (boxes[:, 4] <= 7500)):
        if not i:
            continue
        x, y, w, h, area = boxes[i]
        if min(w, h) < 5 or max(w, h) > 3 * min(w, h) or area < 0.3 * w * h:
            continue
        if not x or not y or x + w == image.shape[1] or y + h == image.shape[0]:
            continue  # clipped shape, unreliable centroid
        rect = np.s_[y : y + h, x : x + w]
        pixels = image[rect][labels[rect] == i]
        if pixels.std(0).max() < 13:
            patches.append(
                _Patch(
                    centres[i],
                    float(area**0.5),
                    pixels.mean(0),
                    w / h,
                    i,
                    area > 0.85 * w * h,
                )
            )
    return sorted(patches, key=lambda p: p.size, reverse=True)[:128], labels


def _pairs(left, right):
    """Mutual best matches only. Include stationary lookalikes in the search."""
    if not left or not right:
        return

    def features(patches):
        return np.array(
            [
                [*p.centre, *p.colour, 2 * np.log(p.size), np.log(p.aspect)]
                for p in patches
            ]
        )

    delta = np.abs(features(left)[:, None] - features(right)[None, :])
    distance = np.linalg.norm(delta[:, :, :2], axis=2)
    colour = np.linalg.norm(delta[:, :, 2:5], axis=2)
    cost = colour / 15 + delta[:, :, 5] + 0.28 * delta[:, :, 6] + distance / 250
    reverse = cost.argmin(0)
    for i, j in enumerate(cost.argmin(1)):
        if reverse[j] != i or cost[i, j] > 0.9:
            continue
        a, b = left[i], right[j]
        size = min(a.size, b.size)
        if not max(16, 0.65 * size) < distance[i, j] < min(235, 8 * size):
            continue
        # Repeated details can pass a round trip by chance.
        limit = cost[i, j] + 0.15
        if (cost[i] < limit).sum() != 1 or (cost[:, j] < limit).sum() != 1:
            continue
        if _crowded(a, left, distance[i, j]) or _crowded(b, right, distance[i, j]):
            continue
        yield a, b


def _crowded(patch, others, distance):
    for p in others:
        if p is patch or not 0.4 * patch.size < p.size < 2.5 * patch.size:
            continue
        dx, dy = np.abs(p.centre - patch.centre)
        # Animated lettering often reveals a whole row of boxes with
        # different opacities. A colour match can swap their order.
        if patch.rectangular and dy < patch.size / 2 and dx < 10 * patch.size:
            return True
        if np.hypot(dx, dy) < distance and np.linalg.norm(p.colour - patch.colour) < 18:
            return True
    return False


def _missing(a, b, t, image):
    x, y = (1 - t) * a.centre + t * b.centre
    size = (1 - t) * a.size + t * b.size
    crop = image[
        max(0, int(y - size)) : int(y + size), max(0, int(x - size)) : int(x + size)
    ]
    colour = (1 - t) * a.colour + t * b.colour
    similar = np.max(np.abs(crop - colour), axis=2) < 23
    return similar.sum() < 0.48 * size**2


def _surroundingColour(a, b, images, t, sample):
    """Estimate the background only if it stays clear along the path."""
    yy, xx = np.mgrid[-16:17, -16:17]
    radius = np.hypot(xx, yy)
    ring = (radius > 10) & (radius < 16)

    def surround(image, pos, size):
        x, y = pos
        rows = np.rint(y + yy[ring] * size / 10).astype(int)
        cols = np.rint(x + xx[ring] * size / 10).astype(int)
        return image[rows.clip(0, image.shape[0] - 1), cols.clip(0, image.shape[1] - 1)]

    path = (1 - t) * a.centre + t * b.centre
    colours = np.stack(
        [
            surround(images[0], a.centre, a.size),
            surround(images[1], b.centre, b.size),
            surround(sample, path, (1 - t) * a.size + t * b.size),
        ]
    )
    background = np.median(colours.reshape(-1, 3), axis=0)
    contrast = np.max(np.abs(background - a.colour))
    consistent = np.max(np.abs(colours - background), axis=2) < min(40, contrast / 3)
    coverage = consistent.mean(1)
    if contrast > 40 and coverage[2] > 0.6 and coverage.mean() > 0.7:
        return background
    return None


def _transform(source, target, angle, scale):
    matrix = cv2.getRotationMatrix2D(tuple(source.tolist()), angle, scale)
    matrix[:, 2] += target - source
    return matrix


def _register(a, b, images, labels, background):
    """Align the two shapes and verify both silhouette and nearby texture."""

    def crop(patch, i, angle):
        matrix = _transform(patch.centre, _CENTRE, angle, _UNIT / patch.size)
        rgb = cv2.warpAffine(images[i], matrix, (_SIZE, _SIZE))
        ids = cv2.warpAffine(labels[i], matrix, (_SIZE, _SIZE), flags=cv2.INTER_NEAREST)
        return rgb, (ids == patch.label).astype(np.uint8)

    left, first = crop(a, 0, 0)
    distance = cv2.distanceTransform(1 - first, cv2.DIST_L2, 3)
    weight = np.exp(-distance / (_UNIT * 0.7))
    weight /= weight.sum()
    best = None
    for angle in range(-60, 61, 10):
        right, second = crop(b, 1, angle)
        common = first & second
        iou = common.sum() / max(1, (first | second).sum())
        if iou < 0.72:
            continue
        err = cv2.absdiff(left, right).max(2)
        residual = (np.minimum(1, err / 55) * weight).sum()
        score = iou * 0.38 - residual - 0.0004 * abs(angle)
        if best is None or score > best[0]:
            best = score, angle, second, err
    if best is None:
        return None
    _, angle, second, err = best
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    if background is not None:
        # The flat centre alone omits the outline, highlights and shadows.
        # Leaving those on the inpainted plate makes a second, faded copy
        # of the object. Grow out to the surrounding colour, not through it.
        direction = a.colour - background

        def silhouette(rgb, shape):
            # Only grow towards the matched colour, not into unrelated
            # details that happen to border one of the two silhouettes.
            strength = (rgb - background) @ direction / (direction @ direction)
            foreground = (strength > 0.25).astype(np.uint8)
            nearby = cv2.dilate(shape, kernel, iterations=4)
            _, ids = cv2.connectedComponents((foreground & nearby) | shape)
            ink = np.isin(ids, np.unique(ids[shape > 0])).astype(np.float32)
            return cv2.GaussianBlur(cv2.dilate(ink, None), (5, 5), 1)

        right, _ = crop(b, 1, angle)
        inkA, inkB = silhouette(left, first), silhouette(right, second)
        if np.minimum(inkA, inkB).sum() < 0.65 * np.maximum(inkA, inkB).sum():
            return None
        return _Layer(a, b, angle, inkA, inkB)

    # Let adjoining colours follow, but only where contiguous with the
    # match. Feather away from the core so the attachment isn't cut off.
    core = first & second
    agree = (cv2.blur((err < 23).astype(np.float32), (5, 5)) > 0.79).astype(np.uint8)
    joined = cv2.morphologyEx(agree | core, cv2.MORPH_CLOSE, kernel, iterations=2)
    n, ids = cv2.connectedComponents(joined)
    keep = np.bincount(ids[core > 0], minlength=n) > 0
    keep[0] = False
    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 3)
    tail = cv2.dilate(keep[ids].astype(np.float32), kernel)
    tail = cv2.GaussianBlur(tail, (5, 5), 1) * np.clip(2.5 - distance * 2 / _UNIT, 0, 1)

    def mask(shape):
        ink = cv2.dilate(shape.astype(np.float32), kernel)
        ink = cv2.GaussianBlur(ink, (5, 5), 0.9)
        return np.maximum(tail, ink)

    return _Layer(a, b, angle, mask(first), mask(second))


def _linkedLayer(a, b, images, labels):
    # Register both parts on the first axis. Estimate scale from their
    # length, but don't shrink a whole limb when its elbow bends.
    angle = np.degrees(turnAngle(a, b))
    poses, masks = [], []
    length = (a.length + b.length) / 2
    for part, image, ids, rotation in zip(
        (a, b), images, labels, (0, angle), strict=True
    ):
        span = np.clip(part.length, length * 0.91, length * 1.09)
        centre = part.tip - part.axis * span * 0.42
        scale = _SIZE / 2 / span
        poses.append(_Pose(centre, _UNIT / scale))
        mat = _transform(centre, _CENTRE, rotation, scale)
        matte = linkMatte(part, image, ids, mat, a.axis, _SIZE)
        if matte is None:
            return None
        masks.append(matte)
    if np.minimum(*masks).sum() < 0.54 * np.maximum(*masks).sum():
        return None
    pivot = a.axis * (0.58 * _SIZE / 2 / _UNIT)
    return _Layer(*poses, angle, *masks, pivot, findCrossing(a, b, images, labels))


@dataclass(eq=False)
class _Layer:
    a: _Pose
    b: _Pose
    angle: float
    first: np.ndarray
    second: np.ndarray
    pivot: np.ndarray | None = None
    crossing: Crossing | None = None

    def place(self, t, size, *, erase=False):
        centre = self.a.centre * (1 - t) + self.b.centre * t
        radius = self.a.size * (1 - t) + self.b.size * t
        if self.pivot is not None:
            # The root moves with the drawing. Its offset to the centre
            # rotates with the part, not along the chord between poses.
            def offset(turn, size):
                rot = cv2.getRotationMatrix2D((0, 0), -turn, size)
                return rot[:, :2] @ self.pivot

            centre += offset(t * self.angle, radius)
            centre -= (1 - t) * self.a.size * self.pivot + t * offset(
                self.angle, self.b.size
            )
        matrix = _transform(_CENTRE, centre, -t * self.angle, radius / _UNIT)
        # Don't dissolve two slightly different outlines for the entire gap.
        mix = min(1.0, max(0.0, (t - 0.35) / 0.3))
        if self.pivot is not None:
            mix = float(t >= 0.5)
        if self.crossing is not None and not erase:
            mix = 1 - self.crossing.source  # the unobstructed drawing
        matte = cv2.addWeighted(self.first, 1 - mix, self.second, mix, 0)
        if erase and self.pivot is not None and abs(self.angle) > 30:
            # The root belongs to the figure, not the clean background.
            # Keep it in both model inputs, especially on a rotating part.
            yy, xx = np.mgrid[:_SIZE, :_SIZE] - _SIZE // 2
            along = xx * self.pivot[0] + yy * self.pivot[1]
            matte[along < -24] = 0
        mask = cv2.warpAffine(matte, matrix, size)
        if erase and self.crossing is not None and t == self.crossing.source:
            mask = np.maximum(mask, self.crossing.matte)
        return mask, centre, radius, mix


def _weight(mask, frame):
    x = torch.from_numpy(mask).to(frame.device)[None, None]
    return F.interpolate(x, size=frame.shape[-2:], mode="bilinear", align_corners=False)


def _plate(frame, image, mask):
    # Remove the old and new copies before rendering the background; simply
    # painting the travelling shape on top leaves the original trails intact.
    clean = cv2.inpaint(image, (mask > 0.12).astype(np.uint8), 5, cv2.INPAINT_NS)
    rgb = torch.from_numpy(clean).permute(2, 0, 1)[None].to(frame.device).float() / 255
    fill = F.interpolate(
        rgb, size=frame.shape[-2:], mode="bilinear", align_corners=False
    )
    return torch.where(_weight(mask, frame) > 0.12, fill.to(frame.dtype), frame)


def _paint(out, layer, sources, t, size):
    # Work in preview coordinates, but sample the actual source drawings at
    # output resolution. Only allocate a sampling grid for the local patch.
    mask, centre, radius, mix = layer.place(t, size)
    start = _transform(centre, layer.a.centre, t * layer.angle, layer.a.size / radius)
    end = _transform(
        centre, layer.b.centre, (t - 1) * layer.angle, layer.b.size / radius
    )
    return _composite(out, size, mask, centre, radius, sources, start, end, mix)


def _composite(out, size, mask, centre, radius, sources, start, end, mix):
    h, w = out.shape[-2:]
    scale = np.array([w, h]) / size
    x, y = np.maximum(0, np.floor((centre - radius * 3.3) * scale)).astype(int)
    u, v = np.minimum([w, h], np.ceil((centre + radius * 3.3) * scale)).astype(int)
    xx = (torch.arange(x, u, device=out.device) + 0.5) / float(scale[0]) - 0.5
    yy = (torch.arange(y, v, device=out.device)[:, None] + 0.5) / float(scale[1]) - 0.5

    def sample(frame, mat):
        coords = [
            (a * xx + b * yy + c + 0.5) * (2 / length) - 1
            for (a, b, c), length in zip(mat, size, strict=True)
        ]
        grid = torch.stack(coords, -1)[None].float()
        return F.grid_sample(
            frame.float(), grid, padding_mode="border", align_corners=False
        )

    if mix == 0:
        ink = sample(sources[0], start)
    elif mix == 1:
        ink = sample(sources[1], end)
    else:
        a = sample(sources[0], start)
        b = sample(sources[1], end)
        ink = torch.lerp(a, b, mix)
    crop = out[:, :, y:v, x:u]
    crop.lerp_(ink, _weight(mask, out)[:, :, y:v, x:u])
    return mask


def _crossing(out, crossing, sources, original, t, size):
    centre = crossing.locate(_preview(original), t)
    if centre is None:
        return None
    first, second = crossing.first, crossing.second
    anchor = (first, second)[crossing.source].centre
    mat = _transform(anchor, centre, 0, 1)
    mask = cv2.warpAffine(crossing.matte, mat, size)
    inverse = cv2.invertAffineTransform(mat)
    return _composite(
        out, size, mask, centre, _UNIT, sources, inverse, inverse, crossing.source
    )


def _overlap(a, b, layer):
    return [
        np.linalg.norm(part.tip - pose.centre) < pose.size * 1.5
        for part, pose in ((a, layer.a), (b, layer.b))
    ]


def renderGuarded(
    driver,
    sink,
    left,
    right,
    count,
    steps,
    mask=None,
    *,
    coverage=None,
    motionSupport=0.0,
):
    """Test the actual inbetween nearest half-time. Never process anchors."""
    continuous = getattr(driver, "renderContinuous", None)
    render = continuous if motionSupport >= 0.5 and continuous else driver
    times = [interpolateTimestep(i, count, steps) for i in range(count)]
    sources = (left, right)
    images = (_preview(left), _preview(right))
    patches, labels = zip(*map(_patches, images), strict=True)
    pairs = list(_pairs(*patches))
    region = None
    if mask is not None:
        # A mixed gap also has an ordinary camera pass. Don't introduce
        # another copy of a detail straddling that compositing boundary.
        region = cv2.resize(mask, images[0].shape[1::-1])
        pairs = [
            (a, b)
            for a, b in pairs
            if all(
                region[int(y), int(x)] > 0.95
                for x, y in (a.centre, (a.centre + b.centre) / 2, b.centre)
            )
        ]
    links = list(findLinks(images, region))
    # Moving corners can confirm a pan, but their absence doesn't rule
    # out a moving subject against a detailed stationary background.
    resolve = getattr(driver, "resolveHolds", None)
    if render is not driver or continuous is None or count < 3:
        resolve = None
    if not pairs and not links and not resolve:
        render(right, sink, count, steps)
        return 0

    base = _Collector()
    render(right, base, count, steps)
    if resolve and resolve(base.frames, *sources):
        # Reuse the original drawings and the exact schedule for the
        # entire pair, including any subsequent background repair.
        base.frames.clear()
        driver.cacheFrameReset(left)
        render = continuous
        render(right, base, count, steps)
    if not pairs and not links:
        for frame in base.frames:
            sink.put(frame)
        return 0
    mid = min(range(count), key=lambda i: abs(times[i] - 0.5))
    sample = _preview(base.frames[mid])
    layers = []
    for a, b in pairs:
        if not _missing(a, b, times[mid], sample):
            continue
        background = _surroundingColour(a, b, images, times[mid], sample)
        # Attached details can carry neighbouring ink across a short gap.
        # For a long flight through clutter we can't infer the layer order.
        if background is None and (
            min(a.size, b.size) < 22
            or np.linalg.norm(a.centre - b.centre) > 1.6 * min(a.size, b.size)
        ):
            continue
        layer = _register(a, b, images, labels, background)
        if layer is not None:
            layers.append(layer)
            if len(layers) > 3:
                break
    # A tip may qualify as a compact shape. If both endpoints agree,
    # never move it separately along a chord through the rotating part.
    for a, b, ids in links:
        overlaps = [layer for layer in layers if any(_overlap(a, b, layer))]
        if overlaps and (
            len(overlaps) > 1
            or overlaps[0].pivot is not None
            or not all(_overlap(a, b, overlaps[0]))
        ):
            continue
        if not overlaps and len(layers) >= 3:
            continue
        if not tipMissing(a, b, times[mid], sample):
            if overlaps:
                layers.remove(overlaps[0])
            continue
        link = _linkedLayer(a, b, images, ids)
        if link is not None:
            if overlaps:
                layers.remove(overlaps[0])
            layers.append(link)
    if 0 < len(layers) <= 3:
        repairs = _renderLayers(
            driver,
            render,
            sink,
            sources,
            steps,
            times,
            mid,
            base,
            images,
            layers,
            coverage,
        )
        if repairs:
            return repairs
    for frame in base.frames:
        sink.put(frame)
    return 0


def _renderLayers(
    driver, render, sink, sources, steps, times, mid, base, images, layers, coverage
):
    # Don't animate an isolated detail over a frozen scene. Check both
    # passes before emitting any frames or coverage.
    holdsEndpoint = getattr(driver, "holdsEndpoint", None)
    if holdsEndpoint and holdsEndpoint(base.frames[mid], *sources):
        return 0
    size = images[0].shape[1::-1]
    masks = [
        cv2.dilate(
            np.maximum.reduce(
                [layer.place(t, size, erase=True)[0] for layer in layers]
            ),
            None,
        )
        for t in (0, 1)
    ]
    plates = [_plate(*args) for args in zip(sources, images, masks, strict=True)]
    background = _Collector()
    driver.cacheFrameReset(plates[0])
    render(plates[1], background, len(times), steps)
    driver.cacheFrameReset(sources[1])
    resolve = getattr(driver, "resolveHolds", None)
    if render is driver and resolve and resolve(background.frames, *plates):
        return 0  # Do not paste moving artwork over a stuttering plate.
    if holdsEndpoint and holdsEndpoint(background.frames[mid], *plates):
        return 0
    ends = np.maximum(*masks)
    for t, original, plate in zip(times, base.frames, background.frames, strict=True):
        out = plate.float().clone()
        area = ends
        moving = None
        for layer in layers:
            ink = _paint(out, layer, sources, t, size)
            if layer.crossing is not None:
                extra = _crossing(out, layer.crossing, sources, original, t, size)
                if extra is not None:
                    ink = np.maximum(ink, extra)
            area = np.maximum(area, ink)
            if coverage is not None and layer.pivot is not None:
                moving = ink if moving is None else np.maximum(moving, ink)
        if moving is not None:
            coverage.append(moving)
        cover = cv2.dilate(area, np.ones((13, 13), np.uint8))
        cover = cv2.GaussianBlur(cover, (25, 25), 4.0)
        out = torch.lerp(original.float(), out, _weight(cover, out)).to(original.dtype)
        if out.is_cuda:
            torch.cuda.current_stream(out.device).synchronize()
        sink.put(out)
    return len(layers)
