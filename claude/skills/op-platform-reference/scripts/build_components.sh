#!/bin/bash
# Build all component images of a task repo and FAIL if any docker build failed.
# viash exits 0 even when a docker build fails (op-platform-reference SKILL.md, Testing), so
# this greps the log. Builds are tagged :dev, which Nextflow needs for local runs.
#
# usage: build_components.sh <task_repo> [log_file] [extra viash ns build args...]
# exit: 0 all built; 1 an ERROR in the build log (the failing lines are printed)
set -uo pipefail
repo=${1:?task repo}; shift
log=${1:-$repo/temp/build_$(date +%Y%m%d_%H%M%S).log}; shift || true
mkdir -p "$(dirname "$log")"
cd "$repo"
viash ns build --parallel --setup cachedbuild "$@" 2>&1 | tee "$log" >/dev/null
viash_exit=${PIPESTATUS[0]}
if grep -nE "ERROR|failed to solve|Error response from daemon" "$log" | head -20; then
  echo "BUILD FAILED: see $log" >&2; exit 1
fi
[ "$viash_exit" -ne 0 ] && { echo "viash exited $viash_exit: see $log" >&2; exit 1; }
echo "BUILD OK ($(grep -c 'Building container' "$log") images built or cached; log $log)"
