# 実機なしの試験
- 結合試験（偽ボード 5 台 + 推定側と同じ送り方）: `python3 run_bridge_test.py`（wifi_link.py のパスを冒頭で指定）
- 偽ボードだけ: `python3 fake_boards.py 5 <記録フォルダ>` → 1 行目のポート名を `hand_bridge.py --ports` に渡す
- ボードの物理シミュレーション: `g++ -O1 -I. -std=gnu++17 -w sim_main.cpp finger_link.c -o sim && ./sim`
  （main.cpp はスケッチから関数宣言を付けて作ったもの。スケッチを変えたら作り直しが必要）
