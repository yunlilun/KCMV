#!/usr/bin/env bash
set -e

APP_DIR="$HOME/CyberCAM"
SCRIPT_NAME="cybercam_cn.py"

echo "======================================"
echo " CyberCAM K230 中文相机一键部署"
echo "======================================"

mkdir -p "$APP_DIR"

if [ ! -f "$SCRIPT_NAME" ]; then
    echo "错误：当前目录没有 $SCRIPT_NAME"
    echo "请把 一键部署.sh 和 cybercam_cn.py 放在同一个文件夹再运行。"
    exit 1
fi

echo "[1/4] 安装依赖和中文字体..."
if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update || true
    sudo apt-get install -y \
        python3-opencv \
        python3-numpy \
        python3-pil \
        ffmpeg \
        v4l-utils \
        fonts-wqy-zenhei \
        fonts-wqy-microhei || true
else
    echo "未检测到 apt-get，跳过系统依赖安装。"
fi

echo "[2/4] 复制程序..."
cp -f "$SCRIPT_NAME" "$APP_DIR/$SCRIPT_NAME"
chmod +x "$APP_DIR/$SCRIPT_NAME"

echo "[3/4] 生成启动脚本..."
cat > "$APP_DIR/run.sh" <<EOF
#!/usr/bin/env bash
cd "$APP_DIR"
export DISPLAY="\${DISPLAY:-:0}"
python3 "$SCRIPT_NAME" >> "$APP_DIR/run.log" 2>&1
EOF
chmod +x "$APP_DIR/run.sh"

echo "[4/4] 创建桌面图标..."
DESKTOP_DIR="$HOME/Desktop"
if [ -d "$HOME/桌面" ]; then
    DESKTOP_DIR="$HOME/桌面"
fi
if command -v xdg-user-dir >/dev/null 2>&1; then
    TMP_DESK="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
    if [ -n "$TMP_DESK" ] && [ "$TMP_DESK" != "$HOME" ]; then
        DESKTOP_DIR="$TMP_DESK"
    fi
fi
mkdir -p "$DESKTOP_DIR"

DESKTOP_FILE="$DESKTOP_DIR/CyberCAM.desktop"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=CyberCAM 相机
Comment=K230 中文相机应用
Exec=$APP_DIR/run.sh
Icon=camera-web
Terminal=false
Categories=Graphics;Photography;
EOF
chmod +x "$DESKTOP_FILE"

echo ""
echo "部署完成！"
echo "程序目录：$APP_DIR"
echo "启动脚本：$APP_DIR/run.sh"
echo "桌面图标：$DESKTOP_FILE"
echo ""
echo "你可以："
echo "1. 双击桌面的【CyberCAM 相机】运行"
echo "2. 或者终端执行：$APP_DIR/run.sh"
echo ""
echo "提示：默认会自动尝试 本地摄像头 -> 海康RTSP -> 合成测试画面。"
echo "运行中按 T 合成测试 / Y 海康RTSP / U 本地摄像头。"