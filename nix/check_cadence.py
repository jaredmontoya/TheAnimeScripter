"""Exercise animation timing in the offline Lite smoke test, without weights."""

import numpy as np
import torch

from src.interpolate._timesteps import interpolateTimestep
from src.interpolate.cadence import (
    Gap,
    _earlyThrees,
    _refineMask,
    _sharedMotion,
    _support,
    renderMixed,
)
from src.interpolate.maxine import MaxineInterpolate
from src.interpolate.motionGuard import renderGuarded
from src.interpolate.motionLinks import findCrossing, findLinks
from src.io.frameWindow import FrameSlot
from src.pipeline.executor import ExpandNode


class LinearDriver:
    """Make the expander's chosen sampling positions directly observable."""

    anchor = None

    def cacheFrameReset(self, frame):
        self.anchor = frame

    def __call__(self, frame, sink, count, steps):
        if self.anchor is not None:
            for i in range(count):
                t = interpolateTimestep(i, count, steps)
                sink.put(torch.lerp(self.anchor, frame, t))
        self.anchor = frame


class Sink(list):
    put = list.append

    def end(self):
        pass


def expand(frames, cuts=(), factor=(5, 2), guard=False, driver=None):
    out = Sink()
    node = ExpandNode(
        "interpolate",
        LinearDriver() if driver is None else driver,
        *factor,
        out,
        animationAware=True,
        motionGuard=guard,
    )
    for i, frame in enumerate(frames):
        node.put(FrameSlot(frame, isCut=i in cuts, sourcePos=i + 1))
    node.end()
    num, den = factor
    assert len(out) == 1 + (len(frames) - 1) * num // den
    assert [i for i, slot in enumerate(out) if slot.isCut] == [
        k * num // den for k in cuts
    ]
    return [slot.frame for slot in out]


def checkLocalMotion():
    # A patch of texture moving every tick can produce a large change in
    # one cell. That mustn't pull the surrounding pan onto the drawing grid.
    pan = np.full((24, 24), 1.5, dtype=np.float32)
    speck = pan.copy()
    speck[5, 6] = 15
    assert not _support([pan, pan, speck]).any()

    # A small burst over a uniform pan doesn't justify retiming the pan.
    pose = pan.copy()
    pose[5:13, 4:11] = 10
    changes = [pan, pan, pose, pan, pan, pose]
    scores = [float(a.mean()) for a in changes]
    assert not _earlyThrees(2.2, scores, changes)

    # Two outlines move together. Only the left one passes the local burst
    # threshold, so that threshold must not become the compositing mask.
    edges = np.zeros_like(pan)
    edges[4:12, 3:9] = edges[4:12, 15:21] = 4
    burst = edges.copy()
    burst[:, :12] *= 3
    changes = [edges, edges, burst, edges, edges, burst]
    scores = [float(a.mean()) for a in changes]
    assert _sharedMotion(changes[:3])
    assert _earlyThrees(2.2, scores, changes)
    assert not _earlyThrees(0.0, scores, changes)
    assert not _earlyThrees(2.2, scores[:5], changes[:5])
    changes[-1] = burst[:, ::-1]
    assert not _earlyThrees(2.2, scores, changes)


def checkExposureBoundary():
    # A held shape moves right over a changing background. Keep both the
    # revealed and newly covered strips; trim the continuously moving halo.
    before = [np.full((48, 96), i, np.uint8) for i in (0, 8, 16)]
    after = [np.full((48, 96), i, np.uint8) for i in (24, 32, 40)]
    for frame in before:
        frame[:, 20:56] = 180
    for frame in after:
        frame[:, 40:76] = 180
    mask = np.ones_like(before[0], dtype=np.float32)
    refined = _refineMask(mask, before, after)
    assert np.all(refined[:, 20:76] > 0.95)
    assert np.all(refined[:, :10] == 0) and np.all(refined[:, 86:] == 0)
    # If even the ink moves continuously the test has no reliable matte.
    drift = [np.full((48, 96), i, np.uint8) for i in (0, 8, 16)]
    assert _refineMask(mask, drift, [f + 50 for f in drift]) is mask


def checkMotionGuard():
    # A red disc and a green tile travel in opposite directions. A linear
    # dissolve loses both; recover their paths without endpoint ghosts.
    y, x = torch.meshgrid(torch.arange(160), torch.arange(256), indexing="ij")

    def drawing(t):
        image = torch.zeros(1, 3, 160, 256)
        image[0, 0, (x - 60 - 96 * t) ** 2 + (y - 40) ** 2 < 12**2] = 1
        image[0, 1, 105:125, 180 - int(64 * t) : 204 - int(64 * t)] = 1
        return image

    a, b = drawing(0), drawing(1)
    driver = LinearDriver()
    driver.cacheFrameReset(a)
    out = Sink()
    assert renderGuarded(driver, out, a, b, 3, None) == 2
    assert len(out) == 3 and driver.anchor is b
    for i, frame in enumerate(out, 1):
        assert frame[0, 0, 40, 60 + 24 * i] > 0.99
        assert frame[0, 1, 115, 192 - 16 * i] > 0.99
        assert frame[0, 0, 40, 60] < 0.01 and frame[0, 0, 40, 156] < 0.01
        assert torch.equal(frame[..., :8], a[..., :8])

    class CompleteDriver(LinearDriver):
        def __call__(self, frame, sink, count, steps):
            sink.put(mid)
            self.anchor = frame

    # The model already got it right: no second pass or compositing.
    mid = drawing(0.5)
    out = Sink()
    assert renderGuarded(CompleteDriver(), out, a, b, 1, None) == 0
    assert out[0] is mid
    # Don't repair a real exit or transplant one half of a mixed layer.
    for target, mask in [(torch.zeros_like(b), None), (b, np.zeros((2, 2), "f"))]:
        driver.cacheFrameReset(a)
        out = Sink()
        assert renderGuarded(driver, out, a, target, 1, None, mask) == 0
        assert torch.equal(out[0], torch.lerp(a, target, 0.5))
    frames = expand([a, b], factor=(2, 1), guard=True)
    assert frames[0] is a and frames[2] is b and frames[1][0, 0, 40, 108] > 0.99
    frames = expand([a, b], cuts=[1], factor=(2, 1), guard=True)
    assert torch.equal(frames[1], a)

    # On a mixed gap protect only the top shape. The lower one must still
    # be rendered at the unmodified adjacent-frame time. The first path
    # uses explicit (non-uniform) drawing times on the fractional grid.
    driver.cacheFrameReset(a)
    out = Sink()
    mask = np.zeros((160, 256), "f")
    mask[:80] = 1
    steps = [0.125, 0.375, 0.5, 0.875]
    assert (
        renderMixed(driver, out, [a, a, b], mask, steps, 0, 5, 2, motionGuard=True) == 1
    )
    assert len(out) == 4 and driver.anchor is b
    for i, t in enumerate(steps):
        assert out[i][0, 0, 40, 60 + int(96 * t)] > 0.99
        assert abs(out[i][0, 1, 115, 128] - max(0, (i + 1) * 0.4 - 1)) < 1e-5

    # A row of alternating, differently tinted boxes can produce a
    # mutual best match even when the boxes trade places (e.g. credits).
    boxes = torch.zeros_like(a)
    boxes[0, 0, 80:96, 80:96] = 1
    boxes[0, 1, 80:96, 130:146] = 1
    swapped = boxes[:, [1, 0, 2]]
    driver.cacheFrameReset(boxes)
    out = Sink()
    assert renderGuarded(driver, out, boxes, swapped, 1, None) == 0
    assert torch.equal(out[0], torch.lerp(boxes, swapped, 0.5))

    # A passing occluder across the path of a small object is not a blank
    # background on which it's safe to reconstruct the missing detail.
    mid = torch.zeros_like(a)
    mid[:, 2, :, 70:180] = 1
    out = Sink()
    assert renderGuarded(CompleteDriver(), out, a, b, 1, None) == 0
    assert out[0] is mid


def checkGuardOptions():
    from src.cli.config import CliConfig
    from src.cli.parser import _buildParser
    from src.cli.validator import CliValidationError, _applyImpliedFlags, _finalizeChain

    parser = _buildParser(".")

    def parse(tokens):
        args = CliConfig.fromArgs(parser.parse_args(tokens), parser, tokens).args
        _applyImpliedFlags(args)
        _finalizeChain(args)
        return args

    for method in ("maxine-low", "maxine-medium", "maxine-high", "rife4.26-kernel"):
        opts = ["--interpolate", method, "2.5x", "--motion_guard"]
        args = parse([*opts, "--animation_aware"])
        assert args.scenechange and args.motion_guard
        assert args.chain[0]["method"] == method
        try:
            parse(opts)
        except CliValidationError as exc:
            assert "--motion_guard requires --animation_aware" in str(exc)
        else:
            raise AssertionError("Motion guard without animation timing")


def checkContinuousMotion():
    class Recorder(LinearDriver):
        def __init__(self):
            self.continuous = []

        def renderContinuous(self, frame, sink, count, steps):
            self.continuous.append(count)
            self(frame, sink, count, steps)

    a = torch.rand(1, 3, 96, 160, generator=torch.Generator().manual_seed(7))
    a = a * 0.4 + 0.3
    b, c = a.roll(3, 3), a.roll(9, 3)
    frames = [a, a, a, b, b, b, c]
    for sequence, guard, cuts in (
        (frames, False, ()),
        ([a, b, c], True, ()),
        (frames, True, (3,)),
    ):
        model = Recorder()
        expand(sequence, cuts=cuts, guard=guard, driver=model)
        assert not model.continuous
    model = Recorder()
    expand(frames, guard=True, driver=model)
    assert model.continuous == [7, 7] and model.anchor is c

    # Only the retimed pass and its cleaned background get the override.
    # The adjacent-frame pass must retain the ordinary detector.
    a = torch.zeros(1, 3, 144, 256)
    b = a.clone()
    a[:, 0, 60:84, 64:88] = 1
    b[:, 0, 60:84, 150:174] = 1
    for confirmed in (False, True):
        model = Recorder()
        model.cacheFrameReset(a)
        out = Sink()
        repairs = renderMixed(
            model,
            out,
            [a, a, b],
            np.ones((2, 2), "f"),
            [0.2, 0.4, 0.6, 0.8],
            0,
            5,
            2,
            motionGuard=True,
            motionSupport=0.5 if confirmed else 0.0,
        )
        assert repairs == 1 and model.anchor is b and len(out) == 4
        assert model.continuous == ([4, 4] if confirmed else [])


def checkInterruptedMotion():
    class SnapDriver(LinearDriver):
        holdsEndpoint = staticmethod(MaxineInterpolate.holdsEndpoint)
        resolveHolds = staticmethod(MaxineInterpolate.resolveHolds)

        def __init__(self, pattern):
            self.pattern = pattern
            self.retries = 0

        def __call__(self, frame, sink, count, steps):
            for flag, t in zip(self.pattern, steps, strict=True):
                if flag == ".":
                    sink.put(torch.lerp(self.anchor, frame, t))
                else:
                    sink.put(self.anchor if flag == "A" else frame)
            self.anchor = frame

        def renderContinuous(self, frame, sink, count, steps):
            assert self.anchor is a and frame is b
            self.retries += 1
            super().__call__(frame, sink, count, steps)

    a = torch.zeros(1, 3, 64, 96)
    b = torch.ones_like(a)
    # Reversals and extended stalls are observable even when static
    # scenery dominates tracking. Preserve edge rounding and real holds.
    for pattern, expected in (
        ("A.B.B", "retry"),
        ("..A..", "retry"),
        ("..AB..B", "retry"),
        ("AAAA...", "retry"),
        ("...BB", "retry"),
        ("A...B", "A...B"),
        ("AABBB", "AABBB"),
        ("AA.BB", "AA.BB"),
        ("AAB.", "AABB"),
        (".ABB", "AABB"),
        ("..", ".."),
        ("AB", "AB"),
    ):
        count = len(pattern)
        steps = [(i + 0.5) / count for i in range(count)]
        steps[1] += 0.01
        mixed = np.ones((2, 2), "f")
        for mask, support in ((None, 0.0), (mixed, 0.2), (mixed, 0.4)):
            driver = SnapDriver(pattern)
            driver.cacheFrameReset(a)
            out = Sink()
            repairs = renderGuarded(
                driver, out, a, b, count, steps, mask, motionSupport=support
            )
            assert repairs == 0
            assert driver.retries == int(expected == "retry")
            assert driver.anchor is b and len(out) == count
            flags = "." * count if driver.retries else expected
            for frame, flag, t in zip(out, flags, steps, strict=True):
                if flag == ".":
                    assert torch.equal(frame, torch.lerp(a, b, t))
                else:
                    assert frame is (a if flag == "A" else b)

    frames = [a, a, a, a]
    assert not MaxineInterpolate.resolveHolds(frames, a, a)


def checkMaxineHolds():
    class HoldingDriver(LinearDriver):
        holdsEndpoint = staticmethod(MaxineInterpolate.holdsEndpoint)

        def __init__(self, holdPass):
            self.holdPass = holdPass
            self.calls = 0

        def __call__(self, frame, sink, count, steps):
            self.calls += 1
            if self.holdPass == self.calls:
                # The SDK can repeat either input, rounded to RGB8.
                for t in steps:
                    source = self.anchor if t <= 0.5 else frame
                    sink.put((source * 255).round() / 255)
                self.anchor = frame
            else:
                super().__call__(frame, sink, count, steps)

    a = torch.full((1, 3, 144, 256), 0.1)
    b = a.clone()
    a[:, 0, 60:84, 64:88] = 1
    b[:, 0, 60:84, 150:174] = 1
    # Distinguish the two clean background plates even after inpainting.
    b[:, :, :10] = 0.4
    assert not MaxineInterpolate.holdsEndpoint(a, a, a)
    assert MaxineInterpolate.holdsEndpoint(b, a, b)
    steps = [0.2, 0.5, 0.8]
    for hold in (0, 1, 2):
        driver = HoldingDriver(hold)
        driver.cacheFrameReset(a)
        out = Sink()
        repairs = renderGuarded(driver, out, a, b, 3, steps)
        assert repairs == int(not hold)
        assert driver.calls == (1 if hold == 1 else 2)
        assert driver.anchor is b and len(out) == 3
        if hold:
            expected = Sink()
            reference = HoldingDriver(hold)
            reference.cacheFrameReset(a)
            reference(b, expected, 3, steps)
            assert all(torch.equal(x, y) for x, y in zip(out, expected, strict=True))


def checkRotatingPart():
    # A green bar with a blue tip swings about a translating root. The
    # tip alone is also a valid compact match, but its chord misses the arc.
    yy, xx = np.mgrid[:192, :224]

    def drawing(t):
        x, y = xx - (80 + 16 * t), yy - 64
        angle = t * np.pi / 2
        u, v = np.cos(angle), np.sin(angle)
        along, across = x * u + y * v, y * u - x * v
        image = torch.zeros(1, 3, 192, 224)
        image[0, 1, (along >= 0) & (along <= 60) & (abs(across) <= 8)] = 1
        image[0, 2, (along - 72) ** 2 + across**2 < 9**2] = 1
        return image

    a, b = drawing(0), drawing(1)
    steps = [0.2, 0.5, 0.75]
    driver = LinearDriver()
    driver.cacheFrameReset(a)
    out = Sink()
    assert renderGuarded(driver, out, a, b, len(steps), steps) == 1
    assert driver.anchor is b
    for t, frame in zip(steps, out, strict=True):
        expected = drawing(t)
        for channel in (1, 2):
            part = expected[0, channel].bool()
            assert frame[0, channel, part].mean() > 0.85
        # Follow the full length, including the attachment to the root.
        r = np.arange(4, 57, 4)
        x = np.rint(80 + 16 * t + r * np.cos(t * np.pi / 2)).astype(int)
        y = np.rint(64 + r * np.sin(t * np.pi / 2)).astype(int)
        assert frame[0, 1, y, x].min() > 0.9
    assert out[1][0, 2, 100, 124] < 0.01  # no second tip on the chord

    class ArcDriver(LinearDriver):
        def __call__(self, frame, sink, count, steps):
            sink.put(mid)
            self.anchor = frame

    mid = drawing(0.5)
    out = Sink()
    assert renderGuarded(ArcDriver(), out, a, b, 1, None) == 0
    assert out[0] is mid

    # In a mixed gap the arc sweeps outside both endpoint silhouettes.
    # Protect the moving ink but not the entire surrounding rectangle.
    mask = np.ones((192, 224), "f")
    mask[107:125, 130:149] = 0
    driver.cacheFrameReset(a)
    out = Sink()
    times = [0.2, 0.5, 0.6, 0.8]
    assert (
        renderMixed(driver, out, [a, a, b], mask, times, 0, 5, 2, motionGuard=True) == 1
    )
    assert out[1][0, 2, 115, 139] > 0.95
    mask.fill(0)
    driver.cacheFrameReset(a)
    assert renderGuarded(driver, Sink(), a, b, 1, None, mask) == 0


def checkCrossing():
    # Two tips of the same colour approach one another. Only restore
    # the second one if its narrow band is still visible in the model pass.
    yy, xx = np.mgrid[:196, :240]

    def pair(y, other):
        image = np.zeros((196, 240, 3), "uint8")
        image[y - 8 : y + 9, 93:148, 1] = 255
        image[(xx - 164) ** 2 + (yy - y) ** 2 < 10**2, 2] = 255
        image[other - 10 : other + 11, 76:113, 1] = 255
        image[other - 11 : other + 12, 113:122, 0] = 255
        image[(xx - 135) ** 2 + (yy - other) ** 2 < 9**2, 2] = 255
        return image

    images = [pair(56, 163), pair(119, 142)]
    (match,) = findLinks(images, None)
    a, b, labels = match
    crossing = findCrossing(a, b, images, labels)
    assert crossing is not None
    mid = pair(88, 152)
    assert crossing.locate(mid, 0.5) is None
    mid[:, :, 2] = 0
    assert np.allclose(crossing.locate(mid, 0.5), [117, 152], atol=1)
    mid[:, :, 0] = 0
    assert crossing.locate(mid, 0.5) is None
    # The second tip is already near the other endpoint. Matching it to
    # the swinging tip would reverse their identities.
    assert not list(findLinks([pair(56, 149), images[1]], None))


def checkAmbiguousParts():
    def drawing(y, width):
        image = np.zeros((160, 192, 3), "uint8")
        image[y - 9 : y + 10, 60:125, 1] = 255
        image[y - 10 : y + 11, 128 : 128 + width, 2] = 255
        return image

    # Equal travel to two identical tips: a round trip alone would pick
    # whichever one happened to be labelled first.
    first = drawing(80, 20)
    second = drawing(35, 20)
    assert list(findLinks([first, second], None))
    assert not list(findLinks([first, second | drawing(125, 20)], None))

    # A thin band across the shaft is not a free end. Don't transplant a
    # sleeve while leaving whatever is beyond its cuff behind.
    images = [drawing(y, 7) for y in (50, 110)]
    assert list(findLinks(images, None))
    a, b = [torch.from_numpy(image).permute(2, 0, 1)[None] / 255 for image in images]
    driver = LinearDriver()
    driver.cacheFrameReset(a)
    out = Sink()
    assert renderGuarded(driver, out, a, b, 1, None) == 0
    assert torch.equal(out[0], torch.lerp(a, b, 0.5))


def main():
    torch.set_num_threads(1)
    checkLocalMotion()
    checkExposureBoundary()
    checkMotionGuard()
    checkGuardOptions()
    checkContinuousMotion()
    checkInterruptedMotion()
    checkMaxineHolds()
    checkRotatingPart()
    checkCrossing()
    checkAmbiguousParts()
    texture = torch.rand(1, 3, 96, 160, generator=torch.Generator().manual_seed(7))
    a = texture * 0.4 + 0.3
    b, c, d = (a.roll(x, 3) for x in (3, 9, 18))
    # Accelerating on twos: slower at the left of the middle gap. The
    # on-grid drawings must be exact, including the last one on flush.
    frames = expand([a, a, b, b, c, c, d], factor=(2, 1))
    assert frames[0] is a and frames[4] is b and frames[8] is c and frames[12] is d
    assert (frames[6] - b).abs().mean() < (frames[6] - c).abs().mean()
    # Threes straddle the fractional grid. The first held source tick
    # must already be moving; don't round each gap to a whole output count.
    frames = expand([a, a, a, b, b, b, c])
    assert frames[15] is c and not torch.equal(frames[1], a)
    for k in (3, 4):
        frames = expand([a] * k + [b] * 6, cuts=[k])
        assert all(
            torch.equal(f, a if i < k * 5 // 2 else b) for i, f in enumerate(frames)
        )
    frames = expand([a] * 8 + [b] + [a] * 8)
    assert all(torch.equal(f, b if i in (20, 21) else a) for i, f in enumerate(frames))
    # The two mixed-cadence paths must agree on slot count, not on pixels.
    model = LinearDriver()
    model.cacheFrameReset(a)
    out = Sink()
    renderMixed(
        model, out, [a, a, b], np.array([[1, 0]], "f"), [0.2, 0.4, 0.6, 0.8], 0, 5, 2
    )
    assert len(out) == 4 and model.anchor is b
    assert torch.equal(out[0][..., -1], a[..., -1])
    assert torch.allclose(out[0][..., 0], torch.lerp(a, b, 0.2)[..., 0])
    for slope in (0.35, 1.65):
        for slow in (0.0, 1.0):
            gap = Gap(3, start=slope, end=slope, slowPan=slow)
            samples = [gap.warp(i / 100, "rife4.26-ultra-kernel") for i in range(101)]
            assert samples[0] == 0 and samples[-1] == 1 and np.all(np.diff(samples) > 0)
    pan = Gap(3, slowPan=1.0)
    assert pan.warp(1 / 15, "rife4.26-ultra") > Gap(3).warp(1 / 15, "rife4.26-ultra")
    assert pan.warp(1 / 15, "maxine-high") == 1 / 15
    assert pan.warp(0.5, "rife4.26-ultra") == 0.5


if __name__ == "__main__":
    main()
