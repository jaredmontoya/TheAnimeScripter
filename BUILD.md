# Build Instructions

## Prerequisites

- Python 3.14 installed and accessible from PATH
- Windows 11, Linux, or Apple Silicon macOS 15 or newer (PyTorch 2.15's MPS backend needs it)

The build does not need FFmpeg on the build machine, and deliberately does not bundle it: FFmpeg is GPL, so shipping it inside a release asset would make TAS a redistributor. TAS itself decodes and encodes through the `nelux` wheel, which carries its own FFmpeg libraries; only YouTube URL inputs need the FFmpeg executables (for yt-dlp), which TAS obtains on first use — Windows and Linux download them, macOS installs them via Homebrew.

## Building with Nix

The flake packages the CLI from this checkout, not the portable archive. It targets `x86_64-linux`, the Linux platform supported by the native Python 3.14 wheels. With `nix-command` and `flakes` enabled:

```sh
nix build                         # same as .#lite
./result/bin/tas --version
nix develop -c python main.py -h  # run the working tree
nix flake check                   # check the locks and run a CPU dedup encode
```

`nix build`, `nix run` and `nix develop` accept the same selectors. Pick one; the PyTorch binaries are not interchangeable.

| Selector | Backend | Approximate runtime closure |
|---|---|---:|
| `.#lite` (default) | CPU PyTorch and NCNN/Vulkan | 1.9 GiB |
| `.#cuda` | NVIDIA CUDA, TAS kernels, TensorRT and Maxine, plus NCNN/Vulkan | 11.5 GiB |
| `.#cuda-experimental` | Same CUDA dependencies, plus opt-in Maxine frame generation on SM86 | 11.5 GiB |
| `.#rocm` | AMD HIP (experimental), plus NCNN/Vulkan | 18.4 GiB |

These sizes include dependencies but not model weights or build-time downloads. The host supplies the GPU driver and device access. On NixOS, enable graphics and the appropriate driver; on other distributions the host driver libraries must be visible to the Nix process.

The package and development shell use `TAS_MANAGED_PROFILE` to disable the portable installer. They use FFmpeg and ffprobe from Nix, save output under `./output` by default, download models to `${XDG_DATA_HOME:-~/.local/share}/theanimescripter/weights`, and write logs and metadata under `${XDG_STATE_HOME:-~/.local/state}/theanimescripter`.

`flake.lock` pins the toolchain. After changing `requirements.txt` or any `extra-requirements-linux*.txt`, run `nix develop -c python nix/lock.py` and commit the updated `nix/requirements-lock.json`. This resolves all three profiles with uv and may download several GB to hash the ROCm wheels. Nix fetches only the selected artifacts by hash and installs them offline.

### Experimental Maxine frame generation on Ampere

For **Linux NVIDIA GPUs with compute capability 8.6** (including GeForce RTX 30), try a short clip first:

```sh
nix run .#cuda-experimental -- --input clip.mkv --interpolate maxine-high 2x --scenechange
# For animation with repeated drawings, use this instead:
nix run .#cuda-experimental -- --input clip.mkv --smooth_dedup maxine-high 2x --scenechange
```

`maxine-low`, `maxine-medium` and `maxine-high` were tested on an RTX 3080 Laptop GPU with driver 620.85.02. NVIDIA does **not** support this configuration. Other drivers or GPUs may fail or produce incorrect frames. Use `.#cuda` with RIFE to opt out. Maxine upscaling, denoising and deblurring do not need the adapter.

Like the [Windows VFG experiment](https://github.com/o5-null/vs-framegen/blob/main/docs/smv-vfg-sm86-unlock.md), the [Linux adapter](nix/maxine_sm86.py) selects the Ada kernels and relabels them for SM86 without translating their instructions. This is different from [DLSS-G on Linux](https://github.com/dniminenn/dlssg-open): the Maxine plugin has no native SM86 kernels to select.

The experimental build checks the exact Linux `nvidia-vfx` 0.2.0.0 plugin and the adapted image by SHA-256. A changed SDK fails the build until revalidated. Only when TAS requests frame generation on SM86 does it load a private copy from a temporary directory, then unlink it. `TMPDIR` needs about 210 MiB free and must permit loading shared libraries. No modified NVIDIA binary is included in the package, and neither the driver nor the installed wheel is changed. Review the SDK terms before use.

To check actual interpolation on your GPU, run `nix develop .#cuda-experimental -c python -m nix.check_maxine_sm86`. It compares three generated positions in a 1080p pan to known reference frames in each quality mode.

## Build Process

### Quick Start
Run this from the repository root to build the portable bundle for the platform you are on:
```sh
python build.py
```

The build uses [requirements.txt](requirements.txt) plus the runtime-specific
requirements files as the source of truth for portable dependency installation.
On macOS the build produces an Apple Silicon (arm64) portable Python bundle. The macOS runtime dependencies are not installed at build time: the bundle is pre-seeded with the `macos-mps` profile, and TAS installs them on first run on the user's machine from
`extra-requirements-macos.txt`.

### Output Location
After successful compilation, the executable files will be located in:
```
dist-portable/main/
```

## Runtime Dependencies

TAS automatically downloads and installs additional dependencies as needed:
- Core dependencies are installed from `requirements.txt`
- Runtime profiles are installed from the matching `extra-requirements-*.txt` file with pip

All downloaded dependencies are placed in the same directory as the executable.

## Usage

For detailed usage instructions, refer to:
- [PARAMETERS.MD](PARAMETERS.MD) for comprehensive parameter documentation
- Or run the help command:
```sh
.\python.exe .\main.py -h
```

Linux and macOS portable builds are started through the bundled launcher script instead:

```sh
./run.sh -h
```

Linux x86_64 releases ship as `TAS-<version>-Linux-x86_64.tar.gz`, which holds the bundle's contents with no top-level folder and no dependency profile:

```sh
mkdir TAS && tar -xzf TAS-<version>-Linux-x86_64.tar.gz -C TAS && cd TAS
./run.sh --download_requirements linux-cuda   # or linux-lite, linux-rocm
```

For end users on Windows, the preferred install flow is the portable bootstrap script hosted on the project site:

```powershell
iwr -useb https://tas.nevermindnilas.dev/install.ps1 | iex
```

It installs the portable bundle into the directory where the script was invoked, creates `TheAnimeScripter.cmd` and `tas.cmd`, and can optionally add that directory to the user PATH with `-AddToPath`.

That form prompts for PATH registration during installation.

## Releases

A release is three archives (`TAS-<version>-Windows.zip`, `-macOS-arm64.zip`, `-Linux-x86_64.tar.gz`) hosted in two places:

- **Update host**, `https://updates.nevermindnilas.dev/engine/stable/`. This is where TAS-Standalone and the Adobe panel download the engine. `index.json` lists every retained release with each file's size and SHA-256. Old releases are pruned automatically; a release stays as long as a current frontend build pins it.
- **GitHub release** `v<version>`, which also carries the Standalone and Adobe builds pinned to that engine version.

The `Build-All-Platforms` workflow builds the archives, creates the GitHub release as a draft, and publishes the archives to the update host once all three platforms have built. Each frontend pins one exact engine version, so every engine release is followed by a release of both frontends pinned to it. The `Sync frontends to release` workflow (every 30 minutes, or run by hand) copies those frontend builds from the update host onto the draft. Publish the draft only after both frontends are attached: Standalone installs older than the update host read their update feed from the release GitHub marks as Latest.

A published version cannot be replaced on the update host. If an archive has to change, release a new version. If a job of the release run fails, use "Re-run failed jobs"; "Re-run all jobs" is refused once the version is on the update host, because a rebuild would not be byte-identical.

The sync job also updates releases that are already published: a frontend-only release replaces that frontend's files on the release of the engine it pins. It fails, and keeps failing every 30 minutes, while the Latest release has no Standalone update feed. On GitHub, `prune-releases.yml` runs when a release is published and removes the `.zip`, `.7z` and `.tar.gz` assets of all but the three newest published releases. That includes the frontends' zips on those older releases, not only the engine archives. The update host keeps every engine version a current frontend build pins.

Two things to keep an eye on:

- GitHub switches scheduled workflows off after 60 days without repository activity. If that happens, frontend-only releases stop reaching GitHub until `Sync frontends to release` is enabled again.
- Rolling a frontend back on the update host to a build that pins an older engine leaves the bad build on the newer GitHub release. The sync job fails while that release is Latest. Mark the older release as Latest (`gh release edit v<older> --latest`) or publish a fixed frontend build; do not delete the frontend files from the Latest release.

## Troubleshooting

- Ensure Python 3.14 is properly installed and added to your system PATH
- On Apple Silicon macOS, YouTube URL inputs need `ffmpeg` and `ffprobe` on PATH (TAS runs `brew install ffmpeg` if Homebrew is present)
- Verify you have sufficient disk space for the build process
