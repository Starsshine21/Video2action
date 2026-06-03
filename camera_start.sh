#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/video2act_env.sh"

MODE="background"
WAIT_READY=1
READY_TOPIC="${VIDEO2ACT_CAMERA_READY_TOPIC:-/image_web}"
READY_TIMEOUT="${VIDEO2ACT_CAMERA_READY_TIMEOUT:-60}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --foreground)
      MODE="foreground"
      WAIT_READY=0
      shift
      ;;
    --background)
      MODE="background"
      shift
      ;;
    --wait-ready)
      WAIT_READY=1
      shift
      ;;
    --no-wait-ready)
      WAIT_READY=0
      shift
      ;;
    --topic)
      READY_TOPIC="${2:-}"
      if [[ -z "${READY_TOPIC}" ]]; then
        echo "Missing value for --topic" >&2
        exit 1
      fi
      shift 2
      ;;
    --ready-timeout)
      READY_TIMEOUT="${2:-}"
      if [[ -z "${READY_TIMEOUT}" ]]; then
        echo "Missing value for --ready-timeout" >&2
        exit 1
      fi
      shift 2
      ;;
    *)
      echo "Usage: $0 [--background|--foreground] [--wait-ready|--no-wait-ready] [--topic TOPIC] [--ready-timeout SECONDS]" >&2
      exit 1
      ;;
  esac
done

LOG_DIR="${VIDEO2ACT_CAMERA_LOG_DIR:-${VIDEO2ACT_ROOT}/logs}"
LOG_FILE="${VIDEO2ACT_CAMERA_LOG_FILE:-${LOG_DIR}/camera_start.log}"
PID_FILE="${VIDEO2ACT_CAMERA_PID_FILE:-${VIDEO2ACT_ROOT}/camera_start.pid}"
WARM_RECORDER_LOG_FILE="${VIDEO2ACT_WARM_RECORDER_LOG_FILE:-${LOG_DIR}/camera_warm_recorder.log}"
WARM_RECORDER_PID_FILE="${VIDEO2ACT_WARM_RECORDER_PID_FILE:-${VIDEO2ACT_ROOT}/camera_warm_recorder.pid}"
WARM_RECORDER_READY_FILE="${VIDEO2ACT_WARM_RECORDER_READY_FILE:-${VIDEO2ACT_ROOT}/camera_warm_recorder_ready.json}"
WARM_RECORDER_STATE_FILE="${VIDEO2ACT_WARM_RECORDER_STATE_FILE:-${VIDEO2ACT_ROOT}/camera_warm_recorder_state.json}"
WARM_RECORDER_CONTROL_FILE="${VIDEO2ACT_WARM_RECORDER_CONTROL_FILE:-${VIDEO2ACT_ROOT}/camera_warm_recorder_control.json}"
WARM_RECORDER_OUTPUT_DIR="${VIDEO2ACT_WARM_RECORDER_OUTPUT_DIR:-${VIDEO2ACT_ROOT}/recording}"
WARM_RECORDER_FPS="${VIDEO2ACT_WARM_RECORDER_FPS:-30}"
HUMAN_DAEMON_LOG_FILE="${VIDEO2ACT_HUMAN_DAEMON_LOG_FILE:-${LOG_DIR}/human_inference_daemon.log}"
HUMAN_DAEMON_PID_FILE="${VIDEO2ACT_HUMAN_DAEMON_PID_FILE:-${VIDEO2ACT_ROOT}/.human_inference_daemon/daemon.pid}"
HUMAN_DAEMON_LEGACY_PID_FILE="${VIDEO2ACT_HUMAN_DAEMON_LEGACY_PID_FILE:-${VIDEO2ACT_ROOT}/human_inference_daemon.pid}"
HUMAN_DAEMON_READY_FILE="${VIDEO2ACT_HUMAN_DAEMON_READY_FILE:-${VIDEO2ACT_ROOT}/.human_inference_daemon/ready.json}"
HUMAN_DAEMON_STATE_FILE="${VIDEO2ACT_HUMAN_DAEMON_STATE_FILE:-${VIDEO2ACT_ROOT}/.human_inference_daemon/state.json}"
HUMAN_DAEMON_RUNNER_COUNT="${VIDEO2ACT_HUMAN_DAEMON_RUNNER_COUNT:-2}"
ROBOT_OUTPUT_DAEMON_LOG_FILE="${VIDEO2ACT_ROBOT_OUTPUT_DAEMON_LOG_FILE:-${LOG_DIR}/robot_output_daemon.log}"
ROBOT_OUTPUT_DAEMON_PID_FILE="${VIDEO2ACT_ROBOT_OUTPUT_DAEMON_PID_FILE:-${VIDEO2ACT_ROOT}/.robot_output_daemon/daemon.pid}"
ROBOT_OUTPUT_DAEMON_READY_FILE="${VIDEO2ACT_ROBOT_OUTPUT_DAEMON_READY_FILE:-${VIDEO2ACT_ROOT}/.robot_output_daemon/ready.json}"
ROBOT_OUTPUT_DAEMON_STATE_FILE="${VIDEO2ACT_ROBOT_OUTPUT_DAEMON_STATE_FILE:-${VIDEO2ACT_ROOT}/.robot_output_daemon/state.json}"
ROBOT_OUTPUT_DAEMON_VERSION="${VIDEO2ACT_ROBOT_OUTPUT_DAEMON_VERSION:-5}"

prepare_desktop() {
  if command -v killall >/dev/null 2>&1; then
    killall unclutter >/dev/null 2>&1 || true
  fi

  if command -v unclutter >/dev/null 2>&1; then
    unclutter -idle 5 &
  fi
}

is_pid_alive() {
  local pid="$1"
  [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1
}

read_state_runner_count() {
  local state_file="$1"
  if [[ ! -f "${state_file}" ]]; then
    return 1
  fi
  grep -o '"runner_count"[[:space:]]*:[[:space:]]*[0-9]\+' "${state_file}" 2>/dev/null | head -n1 | grep -o '[0-9]\+'
}

read_state_daemon_version() {
  local state_file="$1"
  if [[ ! -f "${state_file}" ]]; then
    return 1
  fi
  grep -o '"daemon_version"[[:space:]]*:[[:space:]]*[0-9]\+' "${state_file}" 2>/dev/null | head -n1 | grep -o '[0-9]\+'
}

wait_for_camera_ready() {
  local ready_file="$1"
  local state_file="$2"
  local topic="$3"
  local timeout_seconds="$4"
  local waited=0

  echo "正在等待图像话题 ${topic} 的首帧..."
  while (( waited * 2 < timeout_seconds * 2 )); do
    if [[ -f "${ready_file}" ]]; then
      echo "图像话题已就绪：${topic}"
      return 0
    fi
    if [[ -f "${state_file}" ]] && grep -q '"ready":[[:space:]]*true' "${state_file}"; then
      echo "图像话题已就绪：${topic}"
      return 0
    fi
    sleep 0.5
    waited=$((waited + 1))
  done

  echo "等待图像话题超时：${topic}（>${timeout_seconds} 秒），但后台相机和待命录制器会继续运行。" >&2
  return 0
}

if [[ "${MODE}" == "foreground" ]]; then
  echo "正在前台启动相机节点..."
  prepare_desktop
  exec ros2 launch mono2d_body_detect fisheye_body_detect_gdc_mipi.launch.py
fi

mkdir -p "${LOG_DIR}"
EXISTING_CAMERA_PID=""
if [[ -f "${PID_FILE}" ]]; then
  EXISTING_CAMERA_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
fi

if is_pid_alive "${EXISTING_CAMERA_PID}"; then
  CAMERA_PID="${EXISTING_CAMERA_PID}"
  echo "检测到已有相机节点在后台运行，复用现有进程。"
else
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
fi

EXISTING_WARM_RECORDER_PID=""
if [[ -f "${WARM_RECORDER_PID_FILE}" ]]; then
  EXISTING_WARM_RECORDER_PID="$(cat "${WARM_RECORDER_PID_FILE}" 2>/dev/null || true)"
fi
rm -f "${WARM_RECORDER_CONTROL_FILE}"
WARM_RECORDER_COMMAND=$(
  cat <<EOF
source "${SCRIPT_DIR}/video2act_env.sh"
exec python3 "${SCRIPT_DIR}/warm_image_recorder.py" \
  --output-dir "${WARM_RECORDER_OUTPUT_DIR}" \
  --fps "${WARM_RECORDER_FPS}" \
  --topic "${READY_TOPIC}" \
  --ready-file "${WARM_RECORDER_READY_FILE}" \
  --control-file "${WARM_RECORDER_CONTROL_FILE}" \
  --state-file "${WARM_RECORDER_STATE_FILE}"
EOF
)

if is_pid_alive "${EXISTING_WARM_RECORDER_PID}"; then
  WARM_RECORDER_PID="${EXISTING_WARM_RECORDER_PID}"
else
  rm -f "${WARM_RECORDER_READY_FILE}" "${WARM_RECORDER_STATE_FILE}"
  nohup bash -lc "${WARM_RECORDER_COMMAND}" >"${WARM_RECORDER_LOG_FILE}" 2>&1 &
  WARM_RECORDER_PID=$!
  echo "${WARM_RECORDER_PID}" >"${WARM_RECORDER_PID_FILE}"
fi

EXISTING_HUMAN_DAEMON_PID=""
if [[ -f "${HUMAN_DAEMON_PID_FILE}" ]]; then
  EXISTING_HUMAN_DAEMON_PID="$(cat "${HUMAN_DAEMON_PID_FILE}" 2>/dev/null || true)"
fi
if ! is_pid_alive "${EXISTING_HUMAN_DAEMON_PID}" && [[ -f "${HUMAN_DAEMON_LEGACY_PID_FILE}" ]]; then
  EXISTING_HUMAN_DAEMON_PID="$(cat "${HUMAN_DAEMON_LEGACY_PID_FILE}" 2>/dev/null || true)"
fi
if is_pid_alive "${EXISTING_HUMAN_DAEMON_PID}"; then
  EXISTING_HUMAN_DAEMON_RUNNER_COUNT="$(read_state_runner_count "${HUMAN_DAEMON_STATE_FILE}" || true)"
  if [[ -n "${EXISTING_HUMAN_DAEMON_RUNNER_COUNT}" ]] && [[ "${EXISTING_HUMAN_DAEMON_RUNNER_COUNT}" != "${HUMAN_DAEMON_RUNNER_COUNT}" ]]; then
    kill "${EXISTING_HUMAN_DAEMON_PID}" >/dev/null 2>&1 || true
    sleep 0.5
    if is_pid_alive "${EXISTING_HUMAN_DAEMON_PID}"; then
      kill -9 "${EXISTING_HUMAN_DAEMON_PID}" >/dev/null 2>&1 || true
    fi
    EXISTING_HUMAN_DAEMON_PID=""
    rm -f "${HUMAN_DAEMON_PID_FILE}"
  fi
fi
HUMAN_DAEMON_COMMAND=$(
  cat <<EOF
source "${SCRIPT_DIR}/video2act_env.sh"
exec python3 "${SCRIPT_DIR}/human_inference_daemon.py" --pid-file "${HUMAN_DAEMON_PID_FILE}" --ready-file "${HUMAN_DAEMON_READY_FILE}" --state-file "${HUMAN_DAEMON_STATE_FILE}" --runner-count "${HUMAN_DAEMON_RUNNER_COUNT}"
EOF
)
mkdir -p "$(dirname "${HUMAN_DAEMON_PID_FILE}")"
mkdir -p "$(dirname "${HUMAN_DAEMON_READY_FILE}")"
mkdir -p "$(dirname "${HUMAN_DAEMON_STATE_FILE}")"
if is_pid_alive "${EXISTING_HUMAN_DAEMON_PID}"; then
  HUMAN_DAEMON_PID="${EXISTING_HUMAN_DAEMON_PID}"
  echo "${HUMAN_DAEMON_PID}" >"${HUMAN_DAEMON_PID_FILE}"
else
  nohup bash -lc "${HUMAN_DAEMON_COMMAND}" >"${HUMAN_DAEMON_LOG_FILE}" 2>&1 &
  HUMAN_DAEMON_PID=$!
  echo "${HUMAN_DAEMON_PID}" >"${HUMAN_DAEMON_PID_FILE}"
fi

EXISTING_OUTPUT_DAEMON_PID=""
if [[ -f "${ROBOT_OUTPUT_DAEMON_PID_FILE}" ]]; then
  EXISTING_OUTPUT_DAEMON_PID="$(cat "${ROBOT_OUTPUT_DAEMON_PID_FILE}" 2>/dev/null || true)"
fi
if is_pid_alive "${EXISTING_OUTPUT_DAEMON_PID}"; then
  EXISTING_OUTPUT_DAEMON_VERSION="$(read_state_daemon_version "${ROBOT_OUTPUT_DAEMON_STATE_FILE}" || true)"
  if [[ -z "${EXISTING_OUTPUT_DAEMON_VERSION}" ]] || [[ "${EXISTING_OUTPUT_DAEMON_VERSION}" != "${ROBOT_OUTPUT_DAEMON_VERSION}" ]]; then
    kill "${EXISTING_OUTPUT_DAEMON_PID}" >/dev/null 2>&1 || true
    sleep 0.5
    if is_pid_alive "${EXISTING_OUTPUT_DAEMON_PID}"; then
      kill -9 "${EXISTING_OUTPUT_DAEMON_PID}" >/dev/null 2>&1 || true
    fi
    EXISTING_OUTPUT_DAEMON_PID=""
    rm -f "${ROBOT_OUTPUT_DAEMON_PID_FILE}"
  fi
fi
ROBOT_OUTPUT_DAEMON_COMMAND=$(
  cat <<EOF
source "${SCRIPT_DIR}/video2act_env.sh"
exec python3 "${SCRIPT_DIR}/robot_output_daemon.py" --pid-file "${ROBOT_OUTPUT_DAEMON_PID_FILE}" --ready-file "${ROBOT_OUTPUT_DAEMON_READY_FILE}" --state-file "${ROBOT_OUTPUT_DAEMON_STATE_FILE}"
EOF
)
mkdir -p "$(dirname "${ROBOT_OUTPUT_DAEMON_PID_FILE}")"
mkdir -p "$(dirname "${ROBOT_OUTPUT_DAEMON_READY_FILE}")"
mkdir -p "$(dirname "${ROBOT_OUTPUT_DAEMON_STATE_FILE}")"
if is_pid_alive "${EXISTING_OUTPUT_DAEMON_PID}"; then
  ROBOT_OUTPUT_DAEMON_PID="${EXISTING_OUTPUT_DAEMON_PID}"
else
  rm -f "${ROBOT_OUTPUT_DAEMON_READY_FILE}" "${ROBOT_OUTPUT_DAEMON_STATE_FILE}"
  nohup bash -lc "${ROBOT_OUTPUT_DAEMON_COMMAND}" >"${ROBOT_OUTPUT_DAEMON_LOG_FILE}" 2>&1 &
  ROBOT_OUTPUT_DAEMON_PID=$!
  echo "${ROBOT_OUTPUT_DAEMON_PID}" >"${ROBOT_OUTPUT_DAEMON_PID_FILE}"
fi

echo "相机节点已在后台启动"
echo "PID: ${CAMERA_PID}"
echo "日志: ${LOG_FILE}"
echo "PID 文件: ${PID_FILE}"
echo "待命录制器 PID: ${WARM_RECORDER_PID}"
echo "待命录制器日志: ${WARM_RECORDER_LOG_FILE}"
echo "待命录制器 PID 文件: ${WARM_RECORDER_PID_FILE}"
echo "待命录制器控制文件: ${WARM_RECORDER_CONTROL_FILE}"
echo "待命录制器状态文件: ${WARM_RECORDER_STATE_FILE}"
echo "人体推理守护进程 PID: ${HUMAN_DAEMON_PID}"
echo "人体推理守护进程日志: ${HUMAN_DAEMON_LOG_FILE}"
echo "人体推理守护进程 PID 文件: ${HUMAN_DAEMON_PID_FILE}"
echo "人体推理守护进程状态文件: ${HUMAN_DAEMON_STATE_FILE}"
echo "人体推理守护进程常驻 runner 数: ${HUMAN_DAEMON_RUNNER_COUNT}"
echo "机器人输出守护进程 PID: ${ROBOT_OUTPUT_DAEMON_PID}"
echo "机器人输出守护进程日志: ${ROBOT_OUTPUT_DAEMON_LOG_FILE}"
echo "机器人输出守护进程 PID 文件: ${ROBOT_OUTPUT_DAEMON_PID_FILE}"
echo "机器人输出守护进程状态文件: ${ROBOT_OUTPUT_DAEMON_STATE_FILE}"

if [[ "${WAIT_READY}" == "1" ]]; then
  wait_for_camera_ready "${WARM_RECORDER_READY_FILE}" "${WARM_RECORDER_STATE_FILE}" "${READY_TOPIC}" "${READY_TIMEOUT}"
fi
