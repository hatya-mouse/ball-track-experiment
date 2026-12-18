# Ball Tracking Health-Check Evaluation (Proposal 1)

GT（正解ラベル）なしで、既知個数 $N$ の録画クリップを使って `BallDetector` と `Tracker` の挙動を数値化・比較するための評価ツールです。

## 1. セットアップ（録画の配置）

1. 録画動画を `eval/videos/` に配置します（WSL 上から `/mnt/c/...` の絶対パスを直接指定することも可能です）。
2. `eval/dataset.example.json` をコピーして `eval/dataset.json` を作成し、各クリップのパスと期待ボール個数 `expected_balls` を記入します。

```bash
cp eval/dataset.example.json eval/dataset.json
```

`dataset.json` の項目：
- `defaults.jump_threshold_px`: 1フレームあたりの急ジャンプ判定閾値（px、デフォルト `80.0`）
- `clips[].name`: クリップ識別名
- `clips[].video`: `dataset.json` からの相対パス、または絶対パス
- `clips[].expected_balls`: 期待されるボール個数 $N$（個数不定クリップは `null` 指定可）
- `clips[].hsv_lower` / `clips[].hsv_upper`（任意）: `[H, S, V]` でクリップ別の HSV 閾値を上書き

## 2. 基本の使い方（改善ループ）

### ベースラインを記録
```bash
python3 eval/eval.py run --name baseline --build --set-baseline
```

### 改善後に実行（自動的にベースラインと差分比較）
```bash
python3 eval/eval.py run --name exp_v2 --build
```
- `eval/results/baseline.json` が存在する場合、実行後に自動で差分テーブル（`IMPROVED` / `REGRESSED` / `SAME`）を表示します。
- 特定の実行結果と比較したい場合は `--compare <name_or_path>` を指定します。
- デバッグ用に各フレームの CSV（`detections.csv` / `tracks.csv` / `frames.csv`）も残したい場合は `--save-csv` を付けます。

### 過去の実験一覧・任意の2回を比較
```bash
python3 eval/eval.py list
python3 eval/eval.py compare baseline exp_v2
python3 eval/eval.py set-baseline exp_v2
```

## 3. 主な評価指標の見方

| 指標 | 意味 | 望ましい方向 |
| --- | --- | --- |
| `Det Exact Rate` | 検出個数が期待個数 $N$ と一致したフレーム割合 | 高いほど良い（理想 100%） |
| `Det Under / Over Rate` | 検出不足（見逃し proxy）/ 過剰検出（誤検出 proxy）割合 | 低いほど良い（理想 0%） |
| `Det / Track Count MAE` | 個数の平均絶対誤差 $\text{mean}(\lvert c - N \rvert)$ | 低いほど良い（理想 0） |
| `Track Exact Rate` | トラック数が $N$ と一致したフレーム割合 | 高いほど良い（理想 100%） |
| `Unique IDs` / `Excess IDs` | 発行されたユニークID数 / $N$ を超えた余分なID数 | 低いほど良い（理想 `Excess=0`） |
| `Avg Track Life Ratio` | 1つのIDが動画全体に対して平均何%継続したか | 高いほど良い（理想 100%） |
| `ID Interruptions` | 同一IDの途切れ（再出現ギャップ）＋動画終了前の消失回数 | 低いほど良い（理想 0） |
| `Jump Count` / `Jump Rate` | 1フレーム換算の移動距離が閾値を超えた回数・割合 | 低いほど良い（理想 0） |
| `Avg Accel (px/f^2)` | 連続3フレームの加速度（軌跡のガタつき指標） | 低いほど良い |
| `Avg / P95 Frame Time (ms)` | 検出＋追跡の1フレーム処理時間（平均 / 95パーセンタイル） | 低いほど良い |
