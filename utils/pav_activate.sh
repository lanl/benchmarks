#!/bin/bash

# Sets up the shell for running the benchmarks under Pavilion.
# Modeled on the output of `pav make-activate`, with paths relative to this
# file so the repo can be moved.
#
# Usage: source utils/pav_activate.sh

umask 002

# Resolve this file (following symlinks), falling back to $0 for non-bash shells.
_src="${BASH_SOURCE[0]:-$0}"
_dir=$(dirname "$(readlink -f "${_src}")")

export BMARK_UTIL="${_dir}"
export BMARK_TOP="$(dirname "${BMARK_UTIL}")"

# Make sure Pavilion (utils/pavilion) has been pulled down.
"${_dir}/update_submodules.sh"

# Set PAV_CONFIG_DIR to the pavilion config directory in this repo.
# Set PAVBIN to the directory with the pavilion binaries in this repo.
export PAV_CONFIG_DIR="${_dir}/pav_config"
PAVBIN="${_dir}/pavilion/bin"

# Error out if PAVBIN doesn't exist.
if [[ ! -x "${PAVBIN}/pav" ]]; then
    echo "ERROR: PAVBIN NOT SET: ${PAVBIN}/pav does not exist." >&2
    echo "       Try: git submodule update --init --recursive utils/pavilion" >&2
    unset _src _dir PAVBIN
    return 1 2>/dev/null || exit 1
fi
export PAVBIN

# Only prepend PAVBIN to path if it hasn't already been done.
if [[ ! ("${PATH}" =~ "${PAVBIN}") ]]; then
    export PATH="${PAVBIN}:${PATH}"
fi

# Source the script for the `pav cd` command.
source "${_dir}/pavilion/lib/pavilion/commands/cd.sh"

echo "Success:"
echo "  PAVBIN            -- ${PAVBIN}"
echo "  PAV_CONFIG_DIR    -- ${PAV_CONFIG_DIR}"
echo "  PAV COMMIT        -- $(cd "${_dir}/pavilion" && git rev-parse HEAD)"
echo "  PAV CONFIG COMMIT -- $(cd "${_dir}" && git rev-parse HEAD)"

unset _src _dir
