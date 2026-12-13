"""GPU check: nix develop .#cuda-experimental -c python -m nix.check_maxine_sm86"""

from queue import SimpleQueue

import torch

from src.interpolate.maxine import MaxineInterpolate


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
        del model


if __name__ == "__main__":
    main()
