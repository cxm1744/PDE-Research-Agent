#!/usr/bin/env bash
set -e

# OpenFOAM's environment script expects its own arguments, not the CLI's.
args=("$@")
set --
set +e +u
source /opt/openfoam10/etc/bashrc
set -e
set -- "${args[@]}"
if [[ "${WM_PROJECT_VERSION#v}" != 10 ]] || ! command -v blockMesh >/dev/null; then
    echo "Foundation OpenFOAM v10 could not be loaded." >&2
    exit 64
fi
exec "$@"
