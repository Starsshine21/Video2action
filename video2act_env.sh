#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VIDEO2ACT_TROS_SETUP="${VIDEO2ACT_TROS_SETUP:-/opt/tros/humble/setup.bash}"
VIDEO2ACT_ROBOT_SETUP="${VIDEO2ACT_ROBOT_SETUP:-/home/sunrise/companion_robot/install/setup.bash}"
VIDEO2ACT_WORK_DIR="${VIDEO2ACT_WORK_DIR:-/home/sunrise/test}"
VIDEO2ACT_DISPLAY="${VIDEO2ACT_DISPLAY:-:0.0}"
VIDEO2ACT_MONO_LIB_DIR="${VIDEO2ACT_MONO_LIB_DIR:-/home/sunrise/companion_robot/install/mono2d_body_detect/lib}"

source_without_nounset() {
  local target="$1"
  local had_nounset=0

  case $- in
    *u*) had_nounset=1 ;;
  esac

  set +u
  # shellcheck disable=SC1090
  source "${target}"
  local status=$?

  if [[ "${had_nounset}" -eq 1 ]]; then
    set -u
  fi

  return "${status}"
}

if [[ -f "${VIDEO2ACT_TROS_SETUP}" ]]; then
  source_without_nounset "${VIDEO2ACT_TROS_SETUP}"
else
  echo "Missing TROS setup: ${VIDEO2ACT_TROS_SETUP}" >&2
  return 1 2>/dev/null || exit 1
fi

if [[ -f "${VIDEO2ACT_ROBOT_SETUP}" ]]; then
  source_without_nounset "${VIDEO2ACT_ROBOT_SETUP}"
else
  echo "Missing robot ROS setup: ${VIDEO2ACT_ROBOT_SETUP}" >&2
  return 1 2>/dev/null || exit 1
fi

export CAM_TYPE="${CAM_TYPE:-mipi}"
export DISPLAY="${VIDEO2ACT_DISPLAY}"

if [[ -d "${VIDEO2ACT_MONO_LIB_DIR}" ]]; then
  export LD_LIBRARY_PATH="${VIDEO2ACT_MONO_LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

if [[ -d "${VIDEO2ACT_WORK_DIR}" ]]; then
  cd "${VIDEO2ACT_WORK_DIR}" || exit 1
else
  echo "Missing camera work dir: ${VIDEO2ACT_WORK_DIR}" >&2
  return 1 2>/dev/null || exit 1
fi

export VIDEO2ACT_ROOT="${SCRIPT_DIR}"
