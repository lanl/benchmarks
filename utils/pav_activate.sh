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

# Set PAVBIN to the directory with the pavilion binaries in this repo.
PAVBIN="${_dir}/pavilion/bin"

# Make sure Pavilion (utils/pavilion) is pulled down and at the recorded commit.
# This is a no-op if it's already up to date. Benchmark source submodules are
# intentionally NOT fetched here, since some are very large. Fetch the ones you
# need by hand, e.g.: git submodule update --init branson
git -C "${_dir}" submodule update --init --recursive pavilion ||
    echo "WARNING: failed to update utils/pavilion" >&2

# Error out if PAVBIN doesn't exist.
if [[ ! -x "${PAVBIN}/pav" ]]; then
    echo "ERROR: PAVBIN NOT SET: ${PAVBIN}/pav does not exist." >&2
    echo "       Try: git submodule update --init --recursive utils/pavilion" >&2
    unset _src _dir PAVBIN
    # shellcheck disable=SC2317
    return 1 2>/dev/null || exit 1
fi
export PAVBIN

export BMARK_UTIL="${_dir}"
BMARK_TOP="$(dirname "${BMARK_UTIL}")"
export BMARK_TOP

# Set PAV_CONFIG_DIR to the pavilion config directory in this repo.
export PAV_CONFIG_DIR="${_dir}/pav_config"

# Only prepend PAVBIN to path if it hasn't already been done.
if [[ ":${PATH}:" != *":${PAVBIN}:"* ]]; then
    export PATH="${PAVBIN}:${PATH}"
fi

# Source the script for the `pav cd` command.
if [[ -f "${_dir}/pavilion/lib/pavilion/commands/cd.sh" ]]; then
    # shellcheck disable=SC1091
    source "${_dir}/pavilion/lib/pavilion/commands/cd.sh"
fi

echo "Success:"
echo "  PAVBIN            -- ${PAVBIN}"
echo "  PAV_CONFIG_DIR    -- ${PAV_CONFIG_DIR}"
echo "  PAV COMMIT        -- $(git -C "${_dir}/pavilion" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "  BENCHMARKS COMMIT -- $(git -C "${_dir}" rev-parse HEAD 2>/dev/null || echo unknown)"

unset _src _dir
