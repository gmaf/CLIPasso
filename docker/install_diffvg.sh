#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(pwd)"
DIFFVG_DIR="${REPO_DIR}/diffvg"

if [[ ! -d "${DIFFVG_DIR}" ]]; then
  git clone --depth 1 https://github.com/BachiLi/diffvg "${DIFFVG_DIR}"
fi

cd "${DIFFVG_DIR}"
git submodule update --init --recursive

# Python 3.12 support for pybind11.
git -C pybind11 fetch --tags
if [[ "$(git -C pybind11 rev-parse --abbrev-ref HEAD 2>/dev/null || true)" != "v2.12.0" ]]; then
  git -C pybind11 checkout v2.12.0
fi

# CUDA 13 toolchain requires C++17.
if grep -q "CMAKE_CUDA_STANDARD 11" CMakeLists.txt; then
  sed -i 's/CMAKE_CUDA_STANDARD 11/CMAKE_CUDA_STANDARD 17/' CMakeLists.txt
fi
if grep -q -- "-std=c++11" CMakeLists.txt; then
  sed -i 's/-std=c++11/-std=c++17/' CMakeLists.txt
fi
if grep -q "CXX_STANDARD 11" CMakeLists.txt; then
  sed -i 's/CXX_STANDARD 11/CXX_STANDARD 17/' CMakeLists.txt
fi

DIFFVG_CUDA=1 python setup.py install
