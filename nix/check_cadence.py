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


def expand(frames, cuts=(), factor=(5, 2)):
    out = Sink()
    node = ExpandNode("interpolate", LinearDriver(), *factor, out, animationAware=True)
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


def main():
    torch.set_num_threads(1)
    checkLocalMotion()
    checkExposureBoundary()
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
