{
  description = "TheAnimeScripter video enhancement CLI for Linux";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      # NeLux, TAS kernels and the project's RIFE wheel target this ABI.
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      inherit (pkgs) lib;
      lock = lib.importJSON ./nix/requirements-lock.json;
      profiles =
        lib.genAttrs [ "lite" "cuda" "rocm" ] (
          profile: import ./nix/profile.nix { inherit pkgs profile lock; }
        )
        // {
          cuda-experimental = import ./nix/profile.nix {
            inherit pkgs lock;
            profile = "cuda";
            maxineSm86 = true;
          };
        };
      withDefault = f: lib.mapAttrs (_: f) profiles // { default = f profiles.lite; };
    in
    {
      packages.${system} = withDefault (p: p.package);
      devShells.${system} = withDefault (p: p.shell);
      formatter.${system} = pkgs.nixfmt;

      checks.${system} = {
        requirements =
          assert lib.assertMsg (lib.all
            (file: builtins.hashFile "sha256" (./. + "/${file}") == lock.requirements.${file})
            (builtins.attrNames lock.requirements)
          ) "Requirements changed; run nix develop -c python nix/lock.py";
          pkgs.runCommand "tas-requirements" { } "touch $out";
        smoke = profiles.lite.smoke;
      };
    };
}
