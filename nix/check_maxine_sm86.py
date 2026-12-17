"""GPU check: nix develop .#cuda-experimental -c python -m nix.check_maxine_sm86"""

from queue import SimpleQueue

import torch

from src.interpolate._timesteps import gapPlan
from src.interpolate.maxine import MaxineInterpolate
from src.interpolate.motionGuard import renderGuarded


def checkDrawingPan(model, frame):
    # A three-tick drawing exposure at 2.5x. The right half changes
    # contrast, but the left must pan continuously. Maxine's automatic
    # detector can snap individual samples of this pair to either input.
    target = frame.roll(30, 3)
    target[..., 960:] = 1 - target[..., 960:]
    count, steps = gapPlan(0, 3, 5, 2)
    queue = SimpleQueue()
    model.cacheFrameReset(frame)
    assert model._continuousModel is None
    renderGuarded(model, queue, frame, target, count, steps, motionSupport=1.0)
    assert not model._continuousModel.automatic_shot_change_detection_enabled
    for offset in range(4, 30, 4):
        output = queue.get_nowait()
        assert not model.holdsEndpoint(output, frame, target)
        error = (output - frame.roll(offset, 3)).abs()[..., 64:880].mean().item()
        assert error < 0.08, (model.modeName, offset, error)
    assert queue.empty()
    # Return to the ordinary detector with the same cached right drawing.
    assert model.model.automatic_shot_change_detection_enabled
    assert torch.equal(model.I0, target[0])
    model(target.roll(16, 3), queue)
    output = queue.get_nowait()
    assert (output - target.roll(8, 3)).abs()[..., 64:880].mean().item() < 0.02
    # No tracking hint: the detector may veto individual slots, all
    # slots, or none, depending on SDK version and quality mode. Never
    # publish a mix of interior endpoint copies and multiple poses.
    model.cacheFrameReset(frame)
    renderGuarded(model, queue, frame, target, count, steps)
    samples = [queue.get_nowait() for _ in steps]
    assert queue.empty() and torch.equal(model.I0, target[0])
    held = [model.holdsEndpoint(v, frame, target) for v in samples]
    assert not any(held[1:-1]) or held.count(False) < 2, (model.modeName, held)
    print(f"{model.modeName}: seven pan samples without endpoint snaps")


def checkGuard(model, frame):
    # Move a small disc faster than the SDK tracks it. Retain the textured
    # pan elsewhere so that this is not mistaken for a full-frame hold.
    y = torch.arange(1080, device=frame.device)[:, None]
    x = torch.arange(1920, device=frame.device)

    def drawing(offset, centre):
        image = frame.roll(offset, 3)
        image[:, :, 320:680, 128:1516] = 0.1
        image[0, 0, (x - centre) ** 2 + (y - 480) ** 2 < 32**2] = 1
        return image

    left = drawing(0, 510)
    right = drawing(16, 862)
    model.cacheFrameReset(left)
    queue = SimpleQueue()
    steps = [0.25, 0.5, 0.75]
    repairs = renderGuarded(
        model, queue, left, right, len(steps), steps, motionSupport=1.0
    )
    assert repairs == 1, model.modeName
    for centre in (598, 686, 774):
        output = queue.get_nowait()
        assert output[0, 0, 480, centre] > 0.95
        assert output[0, 0, 480, [510, 862]].max() < 0.2
    assert queue.empty() and torch.equal(model.I0, right[0])
    print(f"{model.modeName}: recovered disc and restored original anchor")


@torch.inference_mode()
def main():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6):
        raise SystemExit("This check requires an NVIDIA SM86 GPU.")

    # A textured pan with known ground truth. Cropping away the wraparound
    # edges lets us distinguish real motion from a hold or a cross-fade.
    torch.manual_seed(2026)
    frame = torch.nn.functional.interpolate(
        torch.rand((1, 3, 135, 240), device="cuda"),
        scale_factor=8,
        mode="bilinear",
        align_corners=False,
    )
    for mode in ("maxine-low", "maxine-medium", "maxine-high"):
        model = MaxineInterpolate(mode, width=1920, height=1080)
        assert model.model.automatic_shot_change_detection_enabled
        queue = SimpleQueue()
        model(frame, queue)
        model(frame.roll(16, 3), queue, framesToInsert=3)
        for offset in (4, 8, 12):
            output = queue.get_nowait()
            assert output.shape == frame.shape and torch.isfinite(output).all()
            assert output.min() >= 0 and output.max() <= 1
            error = (output - frame.roll(offset, 3)).abs()[..., 32:-32].mean().item()
            assert error < 0.02, (mode, offset, error)
            print(f"{mode}: {offset:2d}px pan, mean absolute error {error:.4f}")
        assert queue.empty()
        checkDrawingPan(model, frame)
        checkGuard(model, frame)
        del model


if __name__ == "__main__":
    main()
