#!/bin/bash
# Host build of the engine + integration test (Linux, glibc, lavapipe).
set -e
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$R/build/host"
clang++ -std=c++17 -O2 -g -DKAMIFG_HOST_TEST -I"$R/test/shim" -I"$R/test/include" -I"$R/native" -I"$R/build" \
  -I"$R/third_party/qairt/include/QNN" -Wall -Wno-unused-function -Wno-missing-field-initializers \
  "$R/test/fgtest.cpp" "$R/native/fg_engine.cpp" "$R/native/config.cpp" "$R/native/npu.cpp" \
  /usr/lib/aarch64-linux-gnu/libvulkan.so.1 -lpthread -ldl -o "$R/build/host/fgtest"
echo built "$R/build/host/fgtest"
