"""Refresh the Linux artifact lock with `nix develop -c python nix/lock.py`."""

import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "lite": "extra-requirements-linux-lite.txt",
    "cuda": "extra-requirements-linux.txt",
    "rocm": "extra-requirements-linux-rocm.txt",
}


def resolve(profile, requirements):
    # Resolve for one target, not a universal lock containing foreign wheels.
    # The unqualified Linux torch on PyPI would bring CUDA into Lite.
    command = [
        "uv",
        "pip",
        "compile",
        "--no-config",
        "--format",
        "pylock.toml",
        "--python-version",
        "3.14",
        "--python-platform",
        "x86_64-unknown-linux-gnu",
        "--index-strategy",
        "unsafe-best-match",
    ]
    if profile == "lite":
        command.extend(["--torch-backend", "cpu"])
    # Include the matching YouTube JS challenge solver for the packaged Deno.
    result = subprocess.check_output(
        [*command, "requirements.txt", requirements, "-"],
        cwd=ROOT,
        input="yt-dlp[default]\n",
        text=True,
    )
    return select_artifacts(tomllib.loads(result)["packages"])


def select_artifacts(resolved):
    packages = {}
    for package in resolved:
        # uv filters wheels by the target above. Prefer a wheel to an sdist;
        # RIFE is a direct URL, and the TensorRT and ROCm frontends are sdists.
        if wheels := package.get("wheels"):
            artifact = wheels[0]
        else:
            artifact = package.get("archive") or package["sdist"]
        packages[package["name"]] = {
            "url": artifact["url"],
            "sha256": artifact["hashes"]["sha256"],
        }
    return packages


def write_lock(profiles):
    shared = {
        name: artifact
        for name, artifact in profiles["lite"].items()
        if all(packages.get(name) == artifact for packages in profiles.values())
    }
    for packages in profiles.values():
        for name in shared:
            del packages[name]
    lock = {
        "requirements": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in ["requirements.txt", *PROFILES.values()]
        },
        "common": shared,
        **profiles,
    }
    (ROOT / "nix" / "requirements-lock.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )


if __name__ == "__main__":
    write_lock({name: resolve(name, path) for name, path in PROFILES.items()})
