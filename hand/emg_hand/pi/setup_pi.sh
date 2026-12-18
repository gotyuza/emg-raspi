#!/bin/bash
# モーター側ラズパイ（Raspberry Pi OS Bookworm 以降）の準備：一度だけ実行
#   bash setup_pi.sh <推定側PiのIP> [合言葉]
#   例) bash setup_pi.sh 192.168.1.50 hand123
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="${SUDO_USER:-$USER}"
FROM="$1"; KEY="$2"
if [ -z "$FROM" ]; then echo "使い方: bash setup_pi.sh <推定側PiのIP> [合言葉]"; exit 1; fi
ARGS="--from $FROM"
[ -n "$KEY" ] && ARGS="$ARGS --key $KEY"

echo "== pyserial"
sudo apt-get update -qq && sudo apt-get install -y python3-serial
echo "== USB シリアルの権限（dialout）"
sudo usermod -aG dialout "$USER_NAME"
echo "== Wi-Fi の省電力を切る（受信の遅れ・途切れの対策）"
printf "[connection]\nwifi.powersave = 2\n" | sudo tee /etc/NetworkManager/conf.d/99-wifi-powersave-off.conf >/dev/null
sudo systemctl reload NetworkManager || true
sudo iw dev wlan0 set power_save off 2>/dev/null || true
echo "== 自動起動"
sed -e "s|@USER@|$USER_NAME|" -e "s|@DIR@|$DIR|g" -e "s|@ARGS@|$ARGS|" "$DIR/hand_bridge.service" | sudo tee /etc/systemd/system/hand_bridge.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now hand_bridge
sleep 2
systemctl --no-pager --lines=5 status hand_bridge || true
IP=$(hostname -I | awk '{print $1}')
echo
echo "完了。画面: http://$IP:8080   推定側では: python3 live_infer.py ... --send $IP:5010"
echo "（dialout を今回追加した場合は、一度再起動してください: sudo reboot）"
