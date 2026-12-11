#!/bin/bash
# Machine setup checklist (op-platform-reference SKILL.md, last section) as a script.
# usage: check_machine.sh [task_repo] [--gpu]
# Prints PASS/WARN/FAIL per item; exit 1 on any FAIL. Report only the failures to the user.
repo=${1:-}; gpu=0; [ "${2:-}" = "--gpu" ] || [ "${1:-}" = "--gpu" ] && gpu=1
[ "$repo" = "--gpu" ] && repo=""
fails=0
ok()   { echo "[PASS] $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; fails=$((fails+1)); }
has()  { command -v "$1" >/dev/null 2>&1; }

has docker && docker info >/dev/null 2>&1 && ok "docker running" || fail "docker not running / not accessible"
if has viash; then
  v=$(viash --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
  if [ -n "$repo" ] && [ -f "$repo/_viash.yaml" ]; then
    want=$(grep -E '^viash_version' "$repo/_viash.yaml" | grep -oE '[0-9]+\.[0-9]+\.[0-9]+')
    [ "$v" = "$want" ] && ok "viash $v = _viash.yaml" || fail "viash $v != _viash.yaml $want"
  else ok "viash $v"; fi
else fail "viash missing"; fi
if has java; then
  jv=$(java -version 2>&1 | grep -oE '"[0-9]+' | tr -d '"' | head -1)
  [ "${jv:-0}" -ge 11 ] && ok "java $jv" || fail "java $jv < 11"
else fail "java missing"; fi
if has nextflow; then
  nv=$(nextflow -version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
  major=${nv%%.*}
  script_sets=0
  [ -n "$repo" ] && grep -qs 'NXF_SYNTAX_PARSER=.*v1' "$repo/scripts/run_benchmark/run_test_local.sh" && script_sets=1
  if [ "${major:-0}" -ge 25 ] && [ "${NXF_SYNTAX_PARSER:-}" != "v1" ] && [ $script_sets = 0 ]; then
    fail "nextflow $nv needs NXF_SYNTAX_PARSER=v1 (strict parser rejects viash configs), or pin NXF_VER=24.04.3"
  else ok "nextflow $nv (NXF_SYNTAX_PARSER=${NXF_SYNTAX_PARSER:-unset in shell}$([ $script_sets = 1 ] && echo ', v1 exported by run_test_local.sh'))"; fi
else fail "nextflow missing"; fi
has git && ok "git" || fail "git missing"
has uv && ok "uv" || warn "uv missing (needed for old-Python venvs built locally / lamin scripts)"
arch=$(uname -m); [ "$arch" = "x86_64" ] && ok "arch $arch" || warn "arch $arch: export DOCKER_DEFAULT_PLATFORM=linux/amd64 in the shell"
if docker info >/dev/null 2>&1; then
  ok "docker sees $(docker info --format '{{.NCPU}} CPUs, {{.MemTotal}} bytes RAM')"
fi
if [ $gpu = 1 ]; then
  if docker run --rm --gpus all ubuntu nvidia-smi -L >/tmp/check_machine_gpu.txt 2>&1; then
    ok "GPU in container: $(head -1 /tmp/check_machine_gpu.txt)"
  else fail "no GPU inside containers (nvidia-container-toolkit?)"; fi
  echo "       GPU components: assert in the image that torch.cuda.get_arch_list() contains the GPU's sm_XY"
fi
if [ -n "$repo" ]; then
  [ -f "$repo/common/README.md" ] || [ -d "$repo/common/nextflow_helpers" ] && ok "common/ submodule present" || fail "common/ submodule missing (git submodule update --init)"
fi
proj=$(pwd); memdir="$HOME/.claude/projects/$(echo "$proj" | sed 's#[/_]#-#g')/memory"
if [ -L "$memdir" ]; then ok "Claude memory linked: $memdir -> $(readlink "$memdir")"
else warn "Claude memory not linked to notes/memory (run from the project root; new_port.sh links it)"; fi
echo "RESULT: $([ $fails = 0 ] && echo OK || echo FAIL) ($fails FAIL)"
exit $([ $fails = 0 ] && echo 0 || echo 1)
