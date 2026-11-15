#!/usr/bin/env bash
# Build libcg from the cabt engine source (download ptcg_engine_playground.zip
# from the Kaggle Playground data tab; competition-use-only, never commit it).
#
#   CABT_SRC=/path/to/ptcgProgram scripts/build_engine.sh
#   export CABT_LIB=$PWD/build/libcg.<so|dylib>
set -euo pipefail
: "${CABT_SRC:?set CABT_SRC to the extracted ptcgProgram directory}"
out="$(dirname "$0")/../build"
mkdir -p "$out"
ext=so; [[ "$(uname)" == Darwin ]] && ext=dylib
# zero-init: the engine serializes an uninitialized local into search_begin_input,
# which makes that output nondeterministic (tests/parity/parity.py catches it).
# engine_seed.cpp includes Export.cpp unchanged and adds BattleStartSeeded, plus the
# native observation exports of engine_native.h (Hs*).
"${CXX:-clang++}" -std=c++20 -O2 -fPIC -shared -fvisibility=hidden -Wno-switch \
  -ftrivial-auto-var-init=zero -I"$CABT_SRC" \
  "$(dirname "$0")/engine_seed.cpp" -o "$out/libcg.$ext"
echo "built $out/libcg.$ext"
