import logging
import platform
from importlib import import_module
from importlib.util import find_spec

import torch

from src.constants import ADOBE, MANAGED_PROFILE
from src.infra.isCudaInit import CudaChecker
from src.interpolate._timesteps import interpolateTimestep

if ADOBE:
    from src.server.aeComms import progressState


def _isSupportedGpu(capability, system, *, experimental=False):
    """VFX SDK 1.3 ships Video Frame Generation for Ada and Blackwell, plus
    Hopper on Linux. Anything else fails NvVFX_Load with an opaque
    "unknown error (code -1999)", so check up front instead."""
    if capability == (8, 9) or capability[0] >= 10:
        return True
    return system == "Linux" and (
        capability == (9, 0) or (experimental and capability == (8, 6))
    )


class MaxineInterpolate:
    """
    NVIDIA Maxine Video Frame Generation (nvidia-vfx >= 0.2.0.0).

    Quality mode is parsed from `interpolateMethod`: `maxine-low`,
    `maxine-medium`, `maxine-high`.

    API hard limits (VFX SDK 1.3):
      - Inputs are two (3, H, W) float32 CUDA frames; output is the same shape
      - Input dimensions are fixed at load()
      - Ada / Blackwell GPUs (Hopper on Linux); experimental SM86 on Nix
      - On a pair it detects as a shot change, the SDK can skip interpolation
        and return an endpoint instead.

    Every slot goes through the SDK's explicit-timestep mode: it covers the
    gap planner's fractional and --smooth_dedup timesteps as well as the
    integer ladder, which multiplier mode caps at 8x.
    """

    _VALID_MODES = {"LOW", "MEDIUM", "HIGH"}

    def __init__(
        self,
        interpolateMethod: str = "maxine-medium",
        width: int = 1920,
        height: int = 1080,
    ):
        self.interpolateMethod = interpolateMethod
        self.width = width
        self.height = height
        self.modeName = self._parseMode(interpolateMethod)
        self._continuousModel = None

        checker = CudaChecker()
        if not checker.cudaAvailable or checker.rocmAvailable:
            raise RuntimeError(
                "NVIDIA Maxine frame generation requires an NVIDIA CUDA GPU."
            )
        self.device = checker.device

        self.handleModel()

    @classmethod
    def _parseMode(cls, method: str) -> str:
        name = method.lower().replace("maxine", "", 1).lstrip("-").upper()
        if name not in cls._VALID_MODES:
            raise ValueError(
                f"Unknown Maxine frame generation mode '{name}' in "
                f"interpolateMethod '{method}'. Valid: {sorted(cls._VALID_MODES)}"
            )
        return name

    def handleModel(self):
        deviceIdx = self.device.index if self.device.index is not None else 0

        capability = tuple(torch.cuda.get_device_capability(deviceIdx))
        system = platform.system()
        # Only the experimental Nix overlay defers loading the VFG plugin.
        experimental = (
            system == "Linux"
            and MANAGED_PROFILE == "linux-cuda"
            and find_spec("tas_maxine_sm86") is not None
        )
        if not _isSupportedGpu(capability, system, experimental=experimental):
            raise RuntimeError(
                "NVIDIA Maxine frame generation requires an Ada or Blackwell GPU "
                "(RTX 40/50 series; Hopper on Linux); "
                f"{torch.cuda.get_device_name(deviceIdx)} (compute "
                f"{capability[0]}.{capability[1]}) is not supported. "
                "Use a RIFE method instead."
            )

        if ADOBE:
            progressState.update(
                {"status": f"Loading NVIDIA frame generation ({self.modeName})..."}
            )

        try:
            from nvvfx import VideoFrameGeneration
        except ImportError as e:
            raise RuntimeError(
                "NVIDIA Maxine frame generation needs nvidia-vfx 0.2.0.0 or newer."
            ) from e

        if experimental:
            # nvvfx must load the plugin's dependencies first.
            import_module("tas_maxine_sm86").load(capability)

        try:
            self.model = self._loadEffect(VideoFrameGeneration, automatic=True)
        except Exception as e:
            logging.error(f"NVIDIA frame generation load failed: {e}")
            raise

        self.I0 = torch.zeros(
            (3, self.height, self.width), device=self.device, dtype=torch.float32
        )
        self.I1 = torch.zeros_like(self.I0)

        self.firstRun = True

    def _loadEffect(self, effect, *, automatic):
        model = effect(
            mode=effect.Mode[self.modeName],
            device=self.device.index or 0,
            automatic_shot_change_detection_enabled=automatic,
        )
        model.input_width = self.width
        model.input_height = self.height
        model.load()
        return model

    def renderContinuous(self, frame, sink, count, steps):
        """TAS has already confirmed motion across a drawing exposure.

        Maxine can classify timesteps of the same pair differently, snapping
        back to an endpoint mid-move. Shot detection is a load-time option,
        so cache a second SDK effect, sharing the driver's source anchors.
        """
        if self._continuousModel is None:
            from nvvfx import VideoFrameGeneration

            try:
                self._continuousModel = self._loadEffect(
                    VideoFrameGeneration, automatic=False
                )
            except RuntimeError as error:
                logging.warning(
                    "Maxine: cannot load continuous-motion effect; "
                    "keeping automatic shot detection: %s",
                    error,
                )
                self._continuousModel = self.model
        self._render(self._continuousModel, frame, sink, count, steps)

    def _stage(self, target, frame):
        expected = (1, 3, self.height, self.width)
        if tuple(frame.shape) != expected:
            raise ValueError(
                f"Maxine frame generation was built for {expected}, "
                f"expected that shape but got {tuple(frame.shape)}."
            )
        target.copy_(frame[0])

    @torch.inference_mode()
    def cacheFrameReset(self, frame):
        # No feature cache to re-seed: the SDK takes both endpoints every call.
        self._stage(self.I0, frame)
        self.firstRun = False

    @staticmethod
    def _endpoint(sample, left, right):
        """-1 for the left drawing, +1 for the right, 0 for neither or both."""
        tolerance = 1 / 255
        a = (sample - left).abs().amax()
        b = (sample - right).abs().amax()
        return (b <= tolerance).to(torch.int8) - (a <= tolerance).to(torch.int8)

    @classmethod
    def holdsEndpoint(cls, sample, left, right):
        """A shot hold reproduces one input up to RGB8 rounding.

        Identical background plates are safe to composite over.
        """
        return bool(cls._endpoint(sample, left, right))

    @classmethod
    def resolveHolds(cls, frames, left, right):
        """Resolve shot detection once for the pair, before emitting any slots.

        Explicit-timestep mode gives us an image, not a shot flag. A single
        copy at either edge can be rounding. Interior copies among generated
        poses can reverse motion or stall it until a sudden catch-up.
        """
        if len(frames) < 3:
            return False
        # Reduce on the GPU; only transfer one small vector per pair.
        roles = torch.stack([cls._endpoint(f, left, right) for f in frames]).tolist()
        if not any(roles[1:-1]):
            return False
        poses = roles.count(0)
        if poses >= 2:
            return True  # retry the entire pair with one continuous renderer
        if poses == 1:
            # With only one generated sample there's no motion track to
            # justify overriding a cut. Suppress an excursion outside the
            # A -> B switch, but keep a genuine A -> pose -> B sequence.
            i = roles.index(0)
            if i and roles[i - 1] == 1:
                frames[i] = frames[i - 1]
            elif i + 1 < len(roles) and roles[i + 1] == -1:
                frames[i] = frames[i + 1]
        return False

    def __call__(self, frame, interpQueue, framesToInsert: int = 1, timesteps=None):
        self._render(self.model, frame, interpQueue, framesToInsert, timesteps)

    @torch.inference_mode()
    def _render(self, model, frame, interpQueue, framesToInsert, timesteps):
        if self.firstRun:
            self._stage(self.I0, frame)
            self.firstRun = False
            return

        self._stage(self.I1, frame)

        stream = torch.cuda.current_stream(self.device)
        for i in range(framesToInsert):
            result = model.run_at_timestep(
                self.I0,
                self.I1,
                interpolateTimestep(i, framesToInsert, timesteps),
                stream_ptr=stream.cuda_stream,
            )
            # The capsule aliases the SDK's single output buffer, which the next
            # run overwrites, so it has to be copied out before the next slot.
            output = torch.from_dlpack(result.image).unsqueeze(0).clone()
            # The writer copies on its own stream and never waits on this one.
            stream.synchronize()
            interpQueue.put(output)

        self.I0, self.I1 = self.I1, self.I0
        # The staging copy above may still be reading `frame`; finish it before
        # the caller recycles that storage on another stream.
        stream.synchronize()
