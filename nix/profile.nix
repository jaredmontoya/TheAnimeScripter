{
  pkgs,
  profile,
  lock,
  maxineSm86 ? false,
}:
assert maxineSm86 -> profile == "cuda";
let
  inherit (pkgs) lib;
  name = profile + lib.optionalString maxineSm86 "-experimental";
  python = pkgs.python314;
  buildPython = python.withPackages (ps: [
    ps.pip
    ps.setuptools
    ps.wheel
  ]);
  artifacts = lock.common // lock.${profile};
  wheelhouse = pkgs.linkFarm "tas-${profile}-artifacts" (
    lib.mapAttrsToList (_: artifact: {
      name = builtins.replaceStrings [ "%2B" ] [ "+" ] (baseNameOf artifact.url);
      path = pkgs.fetchurl artifact;
    }) artifacts
  );

  # Keep the native wheels together: torch, NeLux and the GPU backends use
  # relative RPATHs across packages. No resolver, network or pip at runtime.
  venv = pkgs.runCommand "tas-${profile}-python" { } ''
    export HOME="$TMPDIR"
    ${python}/bin/python -m venv --without-pip "$out"
    PYTHONPATH=${buildPython}/${python.sitePackages} "$out/bin/python" -m pip install \
      --no-index --no-deps --ignore-installed --no-cache-dir --no-compile \
      --no-build-isolation --find-links=${wheelhouse} \
      ${lib.escapeShellArgs (builtins.attrNames artifacts)}

    # Native helper executables (e.g. Triton's ptxas) expect the FHS loader.
    while IFS= read -r -d "" file; do
      if ${pkgs.patchelf}/bin/patchelf --print-interpreter "$file" >/dev/null 2>&1; then
        ${pkgs.patchelf}/bin/patchelf --set-interpreter ${pkgs.stdenv.cc.bintools.dynamicLinker} "$file"
      fi
    done < <(find "$out/${python.sitePackages}" -type f -executable -print0)
  '';
  site = "${venv}/${python.sitePackages}";
  # nvvfx eagerly loads every plugin on import, even for VSR alone. Defer
  # just VFG to the TAS loader so a preceding restore/upscale cannot pin
  # the stock plugin first. Share the entire CUDA environment by symlink.
  maxineOverlay = pkgs.runCommand "tas-maxine-sm86" { } ''
    mkdir -p "$out/nvvfx/libs"
    cp -rs ${site}/nvvfx/. "$out/nvvfx/"
    ln -s ${site}/nvidia_vfx.libs "$out/"
    mv "$out/nvvfx/libs/libnvVFXVideoFrameGeneration.so" "$out/"
    cp ${./maxine_sm86.py} "$out/tas_maxine_sm86.py"
    ${python}/bin/python "$out/tas_maxine_sm86.py"
  '';
  tools =
    with pkgs;
    [
      ffmpeg-headless
      deno
      pciutils
    ]
    ++ lib.optionals (profile != "lite") [ stdenv.cc ];
  libs = with pkgs; [
    stdenv.cc.cc.lib
    zlib
    glib
    libGL
    vulkan-loader
  ];
  # Driver libraries must come from the host, not from a pinned GPU driver.
  environment = ''
    unset PYTHONHOME PYTHONPATH
    export PYTHONNOUSERSITE=1
    export TAS_MANAGED_PROFILE=linux-${profile}
    export SSL_CERT_FILE="''${SSL_CERT_FILE:-${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt}"
    export PATH="${venv}/bin:${lib.makeBinPath tools}:$PATH"
    export LD_LIBRARY_PATH="${lib.makeLibraryPath libs}:${site}/torch/lib:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  ''
  + lib.optionalString maxineSm86 ''
    export PYTHONPATH="${maxineOverlay}"
  ''
  + lib.optionalString (profile == "cuda") ''
    # Triton's fallback probes /sbin/ldconfig, which doesn't exist on NixOS.
    if [ -e /run/opengl-driver/lib/libcuda.so.1 ]; then
      export TRITON_LIBCUDA_PATH="''${TRITON_LIBCUDA_PATH:-/run/opengl-driver/lib}"
    fi
    for libdir in ${site}/nvidia/*/lib ${site}/tensorrt_libs; do
      if [ -d "$libdir" ]; then export LD_LIBRARY_PATH="$libdir:$LD_LIBRARY_PATH"; fi
    done
  ''
  + lib.optionalString (profile == "rocm") ''
    export LD_LIBRARY_PATH="${site}/_rocm_sdk_core/lib:${site}/_rocm_sdk_libraries/lib:$LD_LIBRARY_PATH"
  '';
  source = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../main.py
      ../src
      ../LICENSE
      ../THIRD_PARTY_NOTICES.md
    ];
  };
  version = builtins.head (
    builtins.match ''__version__ = "([^"]+)"[[:space:]]*'' (builtins.readFile ../src/version.py)
  );
  package = pkgs.writeTextFile {
    pname = "theanimescripter-${name}";
    inherit version;
    destination = "/bin/tas";
    executable = true;
    text = ''
      #!${pkgs.runtimeShell}
      ${environment}
      exec ${venv}/bin/python ${source}/main.py "$@"
    '';
    meta = {
      description = "TheAnimeScripter video enhancement CLI (linux-${name})";
      homepage = "https://github.com/NevermindNilas/TheAnimeScripter";
      license = lib.licenses.agpl3Plus;
      platforms = [ "x86_64-linux" ];
    };
  };
in
{
  inherit package;
  shell = pkgs.mkShell {
    name = "tas-${name}-dev";
    packages = with pkgs; [
      package
      uv
      ruff
      ty
    ];
    shellHook = environment;
  };
  smoke = pkgs.runCommand "tas-${profile}-smoke" { } ''
    export HOME="$TMPDIR/home"
    export CUDA_VISIBLE_DEVICES=""
    ${package}/bin/tas --help > help.txt
    grep -q -- --input help.txt
    ${package}/bin/tas --version | grep -Fx ${version}
    if ${package}/bin/tas --cleanup > cleanup.txt 2>&1; then exit 1; fi
    grep -q 'managed externally' cleanup.txt

    # As in the portable Linux smoke test, every frame is repeated once.
    ${pkgs.ffmpeg-headless}/bin/ffmpeg -loglevel error -f lavfi -i testsrc2=s=320x180:r=15:d=2 -vf fps=30 -c:v mpeg4 input.mp4
    ${package}/bin/tas --input input.mp4 --output output.mp4 --dedup --dedup_method ssim
    test -s "$HOME/.local/state/theanimescripter/TAS-Log.log"

    ${environment}
    PYTHONPATH=${source} python - <<'PY'
    import torch, torchvision, nelux, cv2, frame_analytics, ncnn, onnxruntime, timm
    from rife_ncnn_vulkan_python import wrapped
    from src.infra.getFFMPEG import ensureFFMPEG
    from src.model.registry import weightsDir
    from pathlib import Path

    ensureFFMPEG()
    assert Path(weightsDir) == Path.home() / ".local/share/theanimescripter/weights"
    PY
    PYTHONPATH=${source} python ${./check_cadence.py}
    frames=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 output.mp4)
    test "$frames" -ge 20
    test "$frames" -le 40
    touch "$out"
  '';
}
