#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/video2act_env.sh"

MODE="background"
if [[ "${1:-}" == "--foreground" ]]; then
  MODE="foreground"
elif [[ "${1:-}" == "--background" || -z "${1:-}" ]]; then
  MODE="background"
else
  echo "Usage: $0 [--background|--foreground]" >&2
  exit 1
fi

LOG_DIR="${VIDEO2ACT_CAMERA_LOG_DIR:-${VIDEO2ACT_ROOT}/logs}"
LOG_FILE="${VIDEO2ACT_CAMERA_LOG_FILE:-${LOG_DIR}/camera_start.log}"
PID_FILE="${VIDEO2ACT_CAMERA_PID_FILE:-${VIDEO2ACT_ROOT}/camera_start.pid}"

prepare_desktop() {
  if command -v killall >/dev/null 2>&1; then
    killall unclutter >/dev/null 2>&1 || true
  fi

  if command -v unclutter >/dev/null 2>&1; then
    unclutter -idle 5 &
  fi
}

if [[ "${MODE}" == "foreground" ]]; then
  echo "正在前台启动相机节点..."
  prepare_desktop
  exec ros2 launch mono2d_body_detect fisheye_body_detect_gdc_mipi.launch.py
fi

mkdir -p "${LOG_DIR}"

LAUNCH_COMMAND=$(
  cat <<EOF
source "${SCRIPT_DIR}/video2act_env.sh"
if command -v killall >/dev/null 2>&1; then
  killall unclutter >/dev/null 2>&1 || true
fi
if command -v unclutter >/dev/null 2>&1; then
  unclutter -idle 5 &
fi
exec ros2 launch mono2d_body_detect fisheye_body_detect_gdc_mipi.launch.py
EOF
)

nohup bash -lc "${LAUNCH_COMMAND}" >"${LOG_FILE}" 2>&1 &
CAMERA_PID=$!
echo "${CAMERA_PID}" >"${PID_FILE}"

echo "相机节点已在后台启动"
echo "PID: ${CAMERA_PID}"
echo "日志: ${LOG_FILE}"
echo "PID 文件: ${PID_FILE}"

