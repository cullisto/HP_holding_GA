# HPモデルの格子構造予測

2次元正方格子と3次元単純立方格子で、3種類の遺伝的アルゴリズム（GA）を比較する。[実験計画](docs/experiment_plan.md) に配列、接触数の定義、目標値をまとめた。

## 実行方法

Python 3.14 と NumPy を使用する。プロジェクトのルートで次のコマンドを実行すると、uv が仮想環境を準備する。

```powershell
uv run src/main.py --dimension 2 --length 8 --mode all --seed 42 --population 20 --generations 10
uv run src/main.py --dimension 3 --length 8 --mode all --seed 42 --population 20 --generations 10
```

個別に実行する場合も同じ初期集団を再現できるように、次元、配列、集団サイズ、シードをそろえる。次の例は3次元でボールドウィン進化GAを実行し、最良構造と履歴を保存する。

```powershell
uv run src/main.py --dimension 3 --length 20 --mode baldwin --seed 42 --output output/3d_20_baldwin_42.json
```

| `--mode` | 選択時の接触数 | 交叉・突然変異に渡す構造 |
|---|---|---|
| `darwin` | 局所探索なしで採点 | 元の構造 |
| `baldwin` | 局所探索後 | 元の構造 |
| `lamarck` | 局所探索後 | 局所探索後の構造 |
| `all`（既定） | 3手法を順に実行 | 同じ初期集団のコピーから開始 |

- `--length` で 8（既定）、20、36、48 から選ぶ。任意の配列には `--sequence HPPH` を使う。
- 既定値は2次元、集団100個体、200世代、交叉率0.8、突然変異率0.2、局所探索10回、シード0。詳しくは `uv run src/main.py --help` を参照。
- `uv run src/GA_2d.py` と `uv run src/GA_3d.py` でも次元を固定して実行できる。これらのコマンドでは `--dimension` を省く。

## 結果の読み方

`contacts` は実行中に見つけた最大接触数。`first_best_generation` と `first_best_seconds` はその値を初めて得た世代と経過秒数を示す。初期集団は第0世代とし、計測は初期集団の生成後、最初の評価直前に開始する。既定では指定世代まで実行する。

`--output` を指定すると、JSON の `results` に手法別の結果を保存する。同じパスを指定すると上書きする。

- `best_points` は最良構造の座標列。ボールドウィンでも、発見した改善後の構造を保存する。
- `improvements` は最良値を更新した時点の接触数、座標、世代、経過秒、累積評価回数。目標値への初到達は、接触数が目標以上になる最初の記録から求める。
- `history` は世代ごとの記録。`before` と `after` は個体ごとの局所探索前後の接触数。第1世代以降の先頭はエリートで、前の世代の評価結果を引き継ぐ。評価回数には無効な局所探索候補を含む。

## テスト

```powershell
uv run python -m unittest discover -s tests -v
```
