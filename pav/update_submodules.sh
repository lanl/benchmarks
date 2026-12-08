#!/bin/bash
# Pull down the Pavilion source (pav_src).
#
# Test source submodules are intentionally NOT fetched here, since some are
# very large. Fetch the ones you need by hand, e.g.:
#   git submodule update --init branson

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

git submodule update --init --recursive pav_src
