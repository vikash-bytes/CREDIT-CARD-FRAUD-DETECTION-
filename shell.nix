{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = [ (pkgs.python3.withPackages (ps: [ ps.streamlit ps.numpy ps.pandas ])) ];
}
