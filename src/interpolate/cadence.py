"""Plan drawing exposures before asking a two-frame model for inbetweens.

Work in source time. An exposure of length three still owns exactly three
source ticks; only the *positions* sampled between the drawings can change.
There is never an interpolated image in the history used to plan the next gap.
"""

import logging
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.interpolate._timesteps import gapPlan, sourceOnGrid

# From the first tick after A, see up to the next two drawing changes (B, C)
# even on threes. The two past slots are used to reconstruct mixed exposures.
WINDOW = (2, 5)


def _thumbnail(frame):
    h, w = frame.shape[-2:]
    scale = min(1.0, 480 / max(w, h))
    size = (max(1, round(h * scale)), max(1, round(w * scale)))
    small = F.interpolate(frame, size=size, mode="area")[0].float()
    y = small[0] * 0.299 + small[1] * 0.587 + small[2] * 0.114
    return y.mul_(255).round_().clamp_(0, 255).byte().cpu().numpy()


def _activity(a, b):
    # Ignore codec noise; cap contrast so a few flashing white pixels don't
    # dominate a drawing change. Each cell covers about 8x8 analysis pixels.
    h, w = a.shape
    diff = cv2.absdiff(a, b).astype(np.float32)
    np.clip(diff - 5, 0, 48, out=diff)
    return cv2.resize(
        diff, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA
    )


def _span(onset, scores):
    """Find a short exposure *starting* at a change, never the tail of a hold."""
    for length in (2, 3):
        if len(scores) < length:
            break
        peak = scores[length - 1]
        quiet = max(scores[: length - 1])
        if peak < max(0.14, 1.7 * quiet):
            continue
        if onset is not None and onset < max(0.10, 1.45 * quiet):
            continue
        # A peak isolated in stillness is not evidence of an animated run.
        following = scores[length : length + 3]
        if onset is None and max(following, default=0) < max(0.10, quiet * 1.4):
            continue
        if quiet > 0.08 and following and following[0] > peak * 0.85:
            continue  # acceleration on ones, not a held drawing
        return length
    return 1


def _support(changes, contrast=1.8):
    """Where the last change is a new drawing, not persistent camera motion."""
    quiet = np.maximum.reduce(changes[:-1])
    jump = changes[-1]
    active = jump > 2.2 * quiet + 1.0
    # A texture drifting through a cell (fog, water) can look like a sudden
    # change there. Require a burst over the neighbourhood we'd expand it
    # into too, or adjacent cells will keep switching the whole patch between
    # the camera's timing and the drawing's timing.
    if any(change.mean() > 0.045 for change in changes[:-1]):
        active &= cv2.blur(jump, (5, 5)) > contrast * cv2.blur(quiet, (5, 5)) + 0.65
    # Enclose moving contours, including the space swept between their two
    # positions. Feather outside them, not through the middle of the ink.
    expanded = cv2.dilate(active.astype(np.float32), np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(expanded, (5, 5), 1.0)


def _sharedMotion(changes):
    """Are the same contours moving between drawings and on the drawing tick?

    Compare locations, not speeds. Pool over adjacent cells to allow an
    outline to move. A pan across a held drawing can light up only some
    edges on the drawing tick; retiming just those edges tears it apart.
    """
    quiet = cv2.blur(np.maximum.reduce(changes[:-1]), (3, 3))
    jump = cv2.blur(changes[-1], (3, 3))
    q, j = quiet.sum(), jump.sum()
    if not q or not j:
        return False
    # A uniform background pan is not evidence that two outlines match.
    overlap = np.minimum((quiet - np.median(quiet)) / q, (jump - np.median(jump)) / j)
    return np.maximum(overlap, 0).sum() >= 2 / 3


def _earlyThrees(onset, scores, changes):
    """A weak local rhythm may confirm timing, never a partial silhouette."""
    if onset is None or len(scores) < 6:
        return False
    quiet = max(scores[:2])
    if quiet <= 0.08 or onset <= 1.2 * quiet or scores[2] <= max(0.14, quiet):
        return False
    if scores[2] > 8 or scores[3] >= 0.85 * scores[2]:
        return False  # not a fallback for abrupt pose changes or acceleration on ones
    if scores[5] <= max(0.14, 1.4 * max(scores[3:5])):
        return False
    if not (_sharedMotion(changes[:3]) and _sharedMotion(changes[3:6])):
        return False
    first = _support(changes[:3], contrast=1.6)
    second = _support(changes[3:6], contrast=1.6)
    overlap = first * second
    scale = np.linalg.norm(first) * np.linalg.norm(second)
    return overlap.mean() >= 0.025 and overlap.sum() >= 0.5 * scale


def _refineMask(mask, before, after):
    """Keep texture moving on both sides of a drawing change on camera time."""

    def variation(frames):
        diffs = [cv2.absdiff(frames[0], frame) for frame in frames[1:]]
        return cv2.blur(np.maximum.reduce(diffs).astype(np.float32), (5, 5))

    # A pixel covered or revealed by a turning head may be still in only
    # one pose. Only trim where *both* exposures show continuous movement.
    steady = np.minimum(variation(before), variation(after)) <= 1.5
    padded = cv2.dilate(steady.astype(np.float32), np.ones((9, 9), np.uint8))
    weight = cv2.GaussianBlur(padded, (7, 7), 1.25)
    # Camera motion, compression or translucent effects can invalidate the
    # stillness test. Don't cut through strong contours to refine a boundary.
    jump = cv2.absdiff(before[-1], after[0]).astype(np.float32)
    ink = mask * np.clip(jump - 20, 0, 48)
    if (weight * ink).sum() <= 0.9 * ink.sum():
        return mask
    return mask * weight


def _track(a, b, points):
    moved, status, error = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None)
    valid = (status.ravel() > 0) & (reverse.ravel() > 0) & (error.ravel() < 22)
    valid &= np.linalg.norm(back - points, axis=1) < 1.5
    return moved, valid


def _slope(a, b, points, direction, length, neighbour):
    """Estimate a tangent in units of this gap's average speed.

    Compare velocities of the *same* corners, projected onto this movement.
    The harmonic mean limits overshoot. Unreliable tracks contribute no
    easing: never force an ease-in/ease-out at each and every exposure.
    """
    tracked, valid = _track(a, b, points)
    scale = (direction * direction).sum(axis=1)
    motion = tracked - points
    dot = (motion * direction).sum(axis=1)
    # A turn or an occlusion is not evidence that the object slowed down.
    valid &= dot > 0.7 * np.sqrt(scale * (motion * motion).sum(axis=1))
    ratio = dot / scale
    ratio *= length / neighbour
    ratios = ratio[valid & (ratio > 0)]
    if len(ratios) < max(5, len(points) // 3):
        return 1.0
    speed = float(np.median(ratios))
    return min(1.65, max(0.35, 2 * speed / (1 + speed)))


@dataclass
class Gap:
    span: int = 1
    hold: bool = False
    start: float = 1.0
    end: float = 1.0
    mask: np.ndarray | None = None
    slowPan: float = 0.0
    motionSupport: float = 0.0

    def warp(self, t, method=""):
        # Cubic Hermite with fixed endpoints (0, 1). Bounded slopes keep the
        # samples in order. With unit slopes this is exactly the original t.
        t += t * (1 - t) * ((1 - t) * (self.start - 1) - t * (self.end - 1))
        if method.removesuffix("-kernel") in ("rife4.26-heavy", "rife4.26-ultra"):
            # These share weights. In a timestep sweep on tracked pans their
            # output barely moved before t~.08, then caught up by ~.15.
            # At 2.5x on threes that duplicates the two samples straddling
            # an off-grid drawing (t=14/15 and 1/15). Approximate the inverse
            # response near the ends only, keeping 0, 1 and the middle fixed.
            edge = min(t, 1 - t)
            correction = max(0, 0.075 - edge / 2)
            # On slow camera moves the same sweep needed t~.14 rather
            # than .11 for a 1/15 step. Taper the extra spacing gradually
            # so the step after it doesn't turn into a second hitch.
            correction += self.slowPan * max(0, 0.04 - 0.1 * edge)
            correction = min(2 * edge, correction)
            t += correction if t < 0.5 else -correction
        return t


def _pulse(a, b, peak):
    """The drawing before and after a single-frame accent is nearly identical."""
    return peak > 0.1 and float(_activity(a, b).mean()) < min(0.08, peak * 0.05)


def _plan(previous, anchor, ahead, changes, onset, lastSpan):
    scores = [float(change.mean()) for change in changes]
    span = _span(onset, scores)
    peak = scores[span - 1]
    following = scores[span:]
    target = ahead[span - 1]
    # Protect both sides of A -> accent -> A, including a one-frame accent
    # entered from a drawing exposed for several ticks.
    accent = (following and _pulse(anchor, ahead[span], peak)) or (
        previous is not None and span == 1 and _pulse(previous, target, peak)
    )
    # A cut between shots with similar backgrounds can pass an SSIM test.
    # Protect a large isolated jump too, without declaring a new shot for
    # every fast-moving pose in a sustained action sequence.
    abrupt = peak > max(8, 3 * (onset or 0), 3 * max(following[:3], default=0))
    if peak > 28 or accent or abrupt:
        if span > 1 and max(scores[: span - 1]) > 0.045:
            return Gap()  # retain the moving background up to the change
        return Gap(span, hold=True)
    # Preserve exposure switches such as isolated mouth shapes, title cards,
    # flashes and the break out of a long hold. Don't ease across them.
    if span == 1:
        still = onset is not None and onset < 0.02
        isolated = max(following[:2], default=0) < 0.02
        if peak < 0.008 or (still and isolated):
            return Gap(hold=True)
        return Gap(3) if _earlyThrees(onset, scores, changes) else Gap()

    region = _support(changes[:span])
    mask = cv2.resize(region, anchor.shape[::-1], interpolation=cv2.INTER_LINEAR)
    nextSpan = _span(peak, following)
    moving = max(scores[: span - 1]) > 0.045
    shared = moving and _sharedMotion(changes[:span])
    mixed = moving and not shared and region.mean() < 0.96
    if mixed and nextSpan > 1:
        mask = _refineMask(
            mask, [anchor, *ahead[: span - 1]], ahead[span - 1 : span - 1 + nextSpan]
        )
    points = cv2.goodFeaturesToTrack(
        anchor, 250, 0.008, 6, mask=None if shared else (mask > 0.5).astype(np.uint8)
    )
    gap = Gap(span, mask=mask if mixed else None)
    fallback = Gap() if moving else Gap(span, hold=True)
    if points is None or len(points) < 6:
        # A shape moving off screen can run out of corners before running
        # out of motion. Continue its cadence but don't extrapolate a speed.
        return gap if peak < 5 and lastSpan > 1 else fallback

    points = points.reshape(-1, 2)
    moved, valid = _track(anchor, target, points)
    # A big jump without trackable detail is more likely a new pose or
    # effect than a safe warp. Leave the frames in their authored slots.
    if peak > 5 and valid.mean() < 0.22:
        return fallback
    valid &= np.linalg.norm(moved - points, axis=1) > 1
    if valid.sum() < 6:
        return gap
    # Fraction of candidate corners that both move and track back to
    # their origin. Static background matches must not count as motion.
    gap.motionSupport = float(valid.mean())
    points, moved = points[valid], moved[valid]
    direction = moved - points
    if shared:
        # Median displacement in analysis pixels, measured between poses.
        distance = float(np.median(np.linalg.norm(direction, axis=1)))
        gap.slowPan = min(1.0, max(0.0, (14 - distance) / 10))
    if previous is not None and lastSpan > 1:
        gap.start = _slope(anchor, previous, points, -direction, span, lastSpan)
    if nextSpan > 1:
        gap.end = _slope(
            target, ahead[span + nextSpan - 1], moved, direction, span, nextSpan
        )
    return gap


class Cadence:
    """Small rolling analysis cache. The executor owns all full-size frames."""

    def __init__(self):
        self.samples = deque()
        self.changes = deque()
        self.previous = self.anchor = self.onset = None
        self.lastSpan = 1
        self.remaining = 0
        self.counts = Counter()

    def advance(self, centre, ahead):
        if centre.isCut or self.anchor is None:
            self.samples.clear()
            self.changes.clear()
            self.previous = self.onset = None
            self.anchor = _thumbnail(centre.frame)
            self.lastSpan = 1
            self.remaining = 0
            return Gap()

        if not self.remaining:
            slots = (centre, *ahead)
            for slot in slots[len(self.samples) :]:
                image = _thumbnail(slot.frame)
                prev = self.samples[-1] if self.samples else self.anchor
                self.changes.append(_activity(prev, image))
                self.samples.append(image)
            self.gap = _plan(
                self.previous,
                self.anchor,
                list(self.samples),
                list(self.changes),
                self.onset,
                self.lastSpan,
            )
            self.remaining = self.gap.span
        self.remaining -= 1
        if self.remaining:
            return None

        self.previous = self.anchor
        self.lastSpan = self.gap.span
        for _ in range(self.lastSpan):
            self.anchor = self.samples.popleft()
            self.onset = float(self.changes.popleft().mean())
        self.counts["held" if self.gap.hold else f"on {self.lastSpan}s"] += 1
        if self.gap.mask is not None:
            self.counts["mixed"] += 1
        if self.gap.start != 1 or self.gap.end != 1:
            self.counts["eased"] += 1
        return self.gap

    def report(self):
        logging.info("Animation timing (intervals): %s", dict(self.counts))


class _Collector:
    def __init__(self):
        self.frames = []

    def put(self, frame):
        self.frames.append(frame)


def renderMixed(
    driver,
    sink,
    frames,
    mask,
    steps,
    pos,
    num,
    den,
    *,
    motionGuard=False,
    motionSupport=0.0,
):
    """Use the ordinary adjacent-frame path outside the re-timed region.

    Both paths render straight from the original frames on the same global
    grid. Never interpolate a generated inbetween. Reuse one model, restoring
    its anchor before the second pass; both passes finish on the same B.
    """
    base = _Collector()
    for i, frame in enumerate(frames[1:]):
        count, times = gapPlan(pos + i, pos + i + 1, num, den)
        driver(frame, base, count, times)
        if i < len(frames) - 2 and sourceOnGrid(pos + i + 1, num, den):
            base.put(frame)
    driver.cacheFrameReset(frames[0])
    retimed = _Collector()
    coverage = []
    repairs = 0
    if motionGuard and steps:
        from src.interpolate.motionGuard import renderGuarded

        repairs = renderGuarded(
            driver,
            retimed,
            frames[0],
            frames[-1],
            len(steps),
            steps,
            mask,
            coverage=coverage,
            motionSupport=motionSupport,
        )
    else:
        driver(frames[-1], retimed, len(steps), steps)
    device = frames[0].device
    weight = torch.from_numpy(mask).to(device=device)[None, None]
    weight = F.interpolate(
        weight, size=frames[0].shape[-2:], mode="bilinear", align_corners=False
    )
    for i, (original, new) in enumerate(zip(base.frames, retimed.frames, strict=True)):
        # A long part may sweep across pixels of background that it did
        # not cover at either anchor. Protect only this frame's silhouette.
        blend = weight
        if coverage:
            ink = torch.from_numpy(coverage[i]).to(device=device)[None, None]
            ink = F.interpolate(
                ink, size=weight.shape[-2:], mode="bilinear", align_corners=False
            )
            blend = torch.maximum(weight, ink)
        out = torch.lerp(original.to(new.dtype), new, blend.to(new.dtype))
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        sink.put(out)
    return repairs
