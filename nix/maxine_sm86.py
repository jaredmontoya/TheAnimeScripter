"""Private Linux VFG loader for the cuda-experimental Nix package only."""

import ctypes
import hashlib
import mmap
import struct
import tempfile
from functools import cache
from pathlib import Path

PLUGIN = Path(__file__).with_name("libnvVFXVideoFrameGeneration.so").resolve()
# nvidia-vfx 0.2.0.0, x86_64 Linux. The offsets and CUDA image layout below
# are specific to this exact plugin, not just its advertised SDK version.
STOCK_SHA256 = "9ceef5eee4a61ed7c7f27d48aeaf7cf46d7dbf5d6e4318d591bc5375996422d3"
SM86_SHA256 = "e16774ac07a01c66dd3bcd972e6d8db324b8873b9e1de5f773174bcb4feaffa9"


def _adapt(image: mmap.mmap) -> None:
    if hashlib.sha256(image).hexdigest() != STOCK_SHA256:
        raise RuntimeError("Unknown Maxine VFG plugin; refusing SM86 adaptation.")

    # Select the Ada path for 8.6 in CreateCubinFeature (SM == 89) and
    # CudaCbl::GetGPUArch (major == 8, minor > 8). CUDA itself is untouched.
    image[0x1D62F] = 86
    image[0x1BC4D] = 5

    # Retag the Ada entry in each CUDA fatbin, both its target SM and
    # the embedded ELF's real/virtual SM flags. No instructions are
    # translated: this only works while the kernels run on Ampere as-is.
    pos = 0
    count = 0
    while (pos := image.find(b"\x50\xed\x55\xba", pos)) >= 0:
        header, size = struct.unpack_from("<HQ", image, pos + 6)
        pos += header
        end = pos + size
        while pos < end:
            header, size = struct.unpack_from("<IQ", image, pos + 4)
            cubin = pos + header
            sm = struct.unpack_from("<I", image, pos + 28)[0]
            if sm == 89:
                struct.pack_into("<I", image, pos + 28, 86)
                struct.pack_into("<I", image, cubin + 48, 0x560556)
                count += 1
            pos = cubin + size

    if count != 62 or hashlib.sha256(image).hexdigest() != SM86_SHA256:
        raise RuntimeError("Unexpected SM86 VFG image; refusing to load it.")


def _prepare(destination: Path | None = None) -> None:
    with (
        PLUGIN.open("rb") as src,
        mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_COPY) as image,
    ):
        _adapt(image)
        if destination is not None:
            destination.write_bytes(image)


@cache
def load(capability: tuple[int, int]) -> ctypes.CDLL:
    if capability != (8, 6):
        return ctypes.CDLL(str(PLUGIN), mode=ctypes.RTLD_GLOBAL)

    from src.infra.logAndPrint import logWarning

    logWarning("Using experimental Maxine frame generation on SM86 (Ampere).")
    # dlopen by SONAME will reuse this mapping even after unlink. Never
    # change the installed SDK or put a modified plugin in the Nix closure.
    with tempfile.TemporaryDirectory(prefix="tas-vfg-") as directory:
        private = Path(directory) / PLUGIN.name
        _prepare(private)
        return ctypes.CDLL(str(private), mode=ctypes.RTLD_GLOBAL)


if __name__ == "__main__":
    # Verify both fingerprints at build time without a GPU or a CUDA driver.
    _prepare()
