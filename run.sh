#!/bin/bash

set -e

echo "=========================================="
echo "SmartReach Accessibility Edition"
echo "Voice-Guided Object Grasping Assistant"
echo "=========================================="
echo ""

# 检查 Python 版本
python3 --version

install_portaudio_if_needed() {
	if [[ "$(uname -s)" != "Linux" ]]; then
		return
	fi

	if ! command -v apt-get >/dev/null 2>&1; then
		return
	fi

	if dpkg -s portaudio19-dev >/dev/null 2>&1; then
		return
	fi

	echo "Installing system package: portaudio19-dev"
	if [[ "$(id -u)" -eq 0 ]]; then
		apt-get update
		apt-get install -y portaudio19-dev
	elif command -v sudo >/dev/null 2>&1; then
		sudo apt-get update
		sudo apt-get install -y portaudio19-dev
	else
		echo "ERROR: portaudio19-dev is required for building PyAudio, but sudo is unavailable."
		echo "Please run as root: apt-get update && apt-get install -y portaudio19-dev"
		exit 1
	fi
}

install_portaudio_if_needed

# 安装依赖
echo "Installing dependencies..."
python3 -m pip install -r requirements.txt

# 启动 FastAPI 服务
echo ""
echo "Starting FastAPI server with Uvicorn..."
echo "Open http://localhost:8000 in your browser (optional)"
echo "System will respond to voice commands through microphone"
echo ""

cd backend
python3 -m uvicorn main:app --host 0.0.0.0 --port 8000
