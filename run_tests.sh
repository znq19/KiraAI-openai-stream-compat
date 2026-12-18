#!/bin/sh
# 自检：3.5.0 适配（用量形态 + 聚合路径）与流式内容契约
#
# 用法：
#   KIRA_FW=/path/to/KiraAI sh run_tests.sh     # 用指定框架跑（推荐，3.4.2 / 3.5.0 各跑一遍）
#
# 本插件强依赖 core（Provider/ModelInfo），没有框架源码无法导入，因此必须给 KIRA_FW。
set -e
cd "$(dirname "$0")"
if [ -z "$KIRA_FW" ] || [ ! -d "$KIRA_FW/core" ]; then
  echo "需要 KIRA_FW 指向 KiraAI 源码目录（例如 KIRA_FW=/path/to/KiraAI-3.5.0）"
  exit 2
fi
python3 tests/test_usage_and_streaming.py
python3 tests/test_v352_provider_lifecycle.py
