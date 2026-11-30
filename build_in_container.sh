#!/usr/bin/env bash
# build_in_container.sh — Build and test the Chrono-based simulator inside Podman
# Usage:  ./build_in_container.sh [--rebuild]
#
# The container is uwsbel/projectchrono:latest (Chrono 8.0, Ubuntu 22.04).
# The project source is bind-mounted at /workspace inside the container.
# NOTE: This host requires the ld-linux dynamic-linker as the container entrypoint.
#
# Prerequisites:
#   podman pull uwsbel/projectchrono:latest
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
BUILD_DIR="${PROJECT_DIR}/build_chrono"

if [[ "${1:-}" == "--rebuild" ]]; then
  echo "=== --rebuild: removing ${BUILD_DIR} ==="
  rm -rf "${BUILD_DIR}"
fi

echo "=== Building Robotics Simulator (Project Chrono 8.0) inside container ==="
echo "Source : ${PROJECT_DIR}"
echo "Build  : ${BUILD_DIR}"
echo ""

podman run --rm \
  --entrypoint /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 \
  -v "${PROJECT_DIR}":/workspace:z \
  -w /workspace \
  uwsbel/projectchrono:latest \
  /usr/bin/bash -c '
    set -euo pipefail
    export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
    export LD_LIBRARY_PATH=/sbel/Desktop/chrono/install/lib:${LD_LIBRARY_PATH:-}

    echo "--- Toolchain ---"
    g++ --version | head -1
    cmake --version | head -1
    ninja --version

    echo ""
    echo "--- CMake configure (USE_CHRONO=ON, Irrlicht, Eigen) ---"
    cmake \
      -S /workspace \
      -B /workspace/build_chrono \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DUSE_CHRONO=ON \
      -DChrono_DIR=/sbel/Desktop/chrono/install/lib/cmake/Chrono \
      -DEIGEN3_ROOT=/root/Packages/eigen-3.4.0

    echo ""
    echo "--- Build ---"
    cmake --build /workspace/build_chrono --parallel 4

    echo ""
    echo "--- Unit tests (headless, no display needed) ---"
    ctest --test-dir /workspace/build_chrono --output-on-failure

    echo ""
    echo "=== BUILD SUCCESS ==="
    ls -lh /workspace/build_chrono/robotics_simulator_chrono \
           /workspace/build_chrono/test_all 2>/dev/null || true
  '
