#!/bin/bash
# ╔══════════════════════════════════════╗
# ║   台股 PRO — 一鍵啟動腳本 (Mac)    ║
# ╚══════════════════════════════════════╝
# 使用方法: 雙擊此檔案，或在 Terminal 執行 bash start.sh

set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo ""
echo "╔══════════════════════════════════════╗"
echo "║     台股 PRO API Server              ║"
echo "╚══════════════════════════════════════╝"
echo ""

# ── 檢查 Python ──
if ! command -v python3 &>/dev/null; then
    echo "❌ 找不到 Python 3，請先安裝:"
    echo "   https://www.python.org/downloads/"
    exit 1
fi
PY=$(command -v python3)
echo "✅ Python: $($PY --version)"

# ── 建立虛擬環境 ──
if [ ! -d "venv" ]; then
    echo "📦 建立虛擬環境..."
    $PY -m venv venv
    echo "✅ 虛擬環境建立完成"
fi

# ── 啟動虛擬環境 ──
source venv/bin/activate
echo "✅ 虛擬環境啟動"

# ── 安裝/更新套件 ──
echo "📦 安裝套件..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "✅ 套件安裝完成"
echo ""

# ── 開啟瀏覽器 (3秒後) ──
(sleep 3 && open "http://localhost:8000/docs") &

# ── 啟動 Server ──
echo "🚀 啟動 API Server..."
echo "   http://localhost:8000"
echo "   http://localhost:8000/docs  ← API 文件"
echo ""
echo "   按 Ctrl+C 停止伺服器"
echo ""
python app.py
