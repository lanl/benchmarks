#!/bin/bash

# Based on the output of `pav make-activate`, with absolute paths replaced by
# paths relative to this file so the repo can be moved. Modeled on pav2-lanl's
# activate.sh.
#
# Usage: source pav/activate.sh

umask 002

# Resolve this file (following symlinks), falling back to $0 for non-bash shells.
_src="${BASH_SOURCE[0]:-$0}"
_dir=$(dirname "$(readlink -f "${_src}")")

# Make sure Pavilion (pav_src) has been pulled down.
"${_dir}/update_submodules.sh"

# Set PAV_CONFIG_DIR to the directory with this file.
# Set PAVBIN to the directory with the pavilion binaries in this repo.
export PAV_CONFIG_DIR="${_dir}"
PAVBIN="${PAV_CONFIG_DIR}/pav_src/bin"

# Error out if PAVBIN doesn't exist.
if [[ ! -x "${PAVBIN}/pav" ]]; then
    echo "ERROR: PAVBIN NOT SET: ${PAVBIN}/pav does not exist." >&2
    echo "       Try: git submodule update --init --recursive pav/pav_src" >&2
    unset _src _dir PAVBIN
    return 1 2>/dev/null || exit 1
fi
export PAVBIN

# Only prepend PAVBIN to path if it hasn't already been done.
if [[ ! ("${PATH}" =~ "${PAVBIN}") ]]; then
    export PATH="${PAVBIN}:${PATH}"
fi

# Source the script for the cd command.
source "${PAV_CONFIG_DIR}/pav_src/lib/pavilion/commands/cd.sh"

echo "Success:"
echo "  PAVBIN            -- ${PAVBIN}"
echo "  PAV_CONFIG_DIR    -- ${PAV_CONFIG_DIR}"
echo "  PAV COMMIT        -- $(cd "${_dir}/pav_src" && git rev-parse HEAD)"
echo "  PAV CONFIG COMMIT -- $(cd "${_dir}" && git rev-parse HEAD)"

unset _src _dir
