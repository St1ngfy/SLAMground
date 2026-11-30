#!/usr/bin/env bash
# run_in_container.sh — Launch the Chrono simulator inside Podman with X11 display forwarding
# Usage: ./run_in_container.sh [<config-path>]
#   <config-path>  Path to the JSON config file, relative to the project root.
#                  Inside the container the project is mounted at /workspace, so
#                  config/default.json resolves to /workspace/config/default.json.
#                  Default: config/default.json
#                  Paths with spaces are supported.
#
# NOTE: Build first with ./build_in_container.sh
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:-config/default.json}"
BUILD_DIR="${SCRIPT_DIR}/build_chrono"

# ── Preflight checks ──────────────────────────────────────────────────────────

if [ ! -f "${BUILD_DIR}/robotics_simulator_chrono" ]; then
  echo "ERROR: Binary not found at ${BUILD_DIR}/robotics_simulator_chrono"
  echo "       Run ./build_in_container.sh first."
  exit 1
fi

# Verify that $DISPLAY is set and a corresponding X11 socket exists.
if [ -z "${DISPLAY:-}" ]; then
  echo "ERROR: \$DISPLAY is not set."
  echo "       Start an X11 server (or XWayland) and set DISPLAY before running."
  exit 1
fi

# Determine the socket number from $DISPLAY (e.g. ":0" → "0", ":1.0" → "1")
DISP_NUM="${DISPLAY#:}"
DISP_NUM="${DISP_NUM%%.*}"
X11_SOCKET="/tmp/.X11-unix/X${DISP_NUM}"
if [ ! -S "${X11_SOCKET}" ]; then
  echo "ERROR: X11 socket not found at ${X11_SOCKET}"
  echo "       Verify that an X server is running on display ${DISPLAY}."
  exit 1
fi

# ── X11 authority ─────────────────────────────────────────────────────────────
# Use the active Xauthority file if one is set and exists, otherwise fall back
# to ~/.Xauthority.  If neither is present (e.g. XWayland with no -auth flag),
# skip the mount entirely — no cookie is needed in that case.
XAUTH_MOUNT_ARGS=()
XAUTH_ENV_ARGS=()

CANDIDATE_XAUTH="${XAUTHORITY:-${HOME}/.Xauthority}"
if [ -f "${CANDIDATE_XAUTH}" ] && [ -s "${CANDIDATE_XAUTH}" ]; then
  # Non-empty authority file found — forward it into the container.
  XAUTH_MOUNT_ARGS=(-v "${CANDIDATE_XAUTH}":/root/.Xauthority:ro)
  XAUTH_ENV_ARGS=(-e XAUTHORITY=/root/.Xauthority)
  echo "X11 auth: using ${CANDIDATE_XAUTH}"
else
  echo "X11 auth: no authority file found (XWayland without -auth, or no cookie needed)"
  # Avoid granting broad local access via xhost; the display is already open
  # to local processes when XWayland runs without -auth.
fi

echo "=== Launching Robotics Simulator (Chrono) ==="
echo "Config:  ${CONFIG}"
echo "Display: ${DISPLAY}"
echo ""

podman run --rm \
  --entrypoint /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 \
  -v "${SCRIPT_DIR}":/workspace:z \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  "${XAUTH_MOUNT_ARGS[@]+"${XAUTH_MOUNT_ARGS[@]}"}" \
  -e DISPLAY="${DISPLAY}" \
  "${XAUTH_ENV_ARGS[@]+"${XAUTH_ENV_ARGS[@]}"}" \
  --net=host \
  --security-opt=label=disable \
  -w /workspace/build_chrono \
  uwsbel/projectchrono:latest \
  /usr/bin/bash -c "
    export LD_LIBRARY_PATH=/sbel/Desktop/chrono/install/lib:\${LD_LIBRARY_PATH:-}
    export CHRONO_DATA_DIR=/sbel/Desktop/chrono/install/share/chrono/data/
    exec /workspace/build_chrono/robotics_simulator_chrono /workspace/${CONFIG}
  "
