# HPモデルの格子構造予測

2次元正方格子と3次元単純立方格子で、3種類の遺伝的アルゴリズム（GA）を比較する。[実験計画](docs/experiment_plan.md) に配列、接触数の定義、目標値をまとめた。

## 折り畳み構造をレポート用に描く

[描画関数](src/fold_plot.py) は2次元・3次元の座標を受け取り、拡大しても鮮明なSVGを保存する。GAを実行した直後なら、`best = ga.run_algorithm()` の戻り値を使って `save_fold(best.hp, best.array, "output/folds/best.svg")` と書ける。

```python
from src.fold_plot import save_fold

save_fold("HPPH", [(0, 0), (1, 0), (1, 1), (0, 1)], "output/folds/square.svg", target=1)
```

濃色の丸がH、白い丸がP、数字は1始まりの残基番号。実線は主鎖、橙の破線は鎖上で連続しないH同士の格子接触。Cは接触数、スラッシュの右側が目標接触数、Eは−C。3次元は正射影で描き、接触の判定には投影前の座標を使う。線が交差しても接触を意味しない。

保存済みの試行から再描画するときは次のコマンドを使う。複数手法を含む `src.main` のJSONでは `--mode baldwin` などを指定する。

```powershell
uv run python -m src.fold_plot output/diversity/sq25E_102_lamarck_first-improvement.json -o output/folds/sq25E_trial.svg
uv run python -m src.fold_plot output/numba/first-improvement/experiment/3d_48_112_lamarck.json.gz --by time -o output/folds/3d48.svg
```

- 既定は実行終了までの最良解。時間と世代の比較を保存した記録では `--by time` で制限時間まで、`--by generation` で指定世代までの最良解を選ぶ。図の Gen. はその構造を発見した世代。
- `--no-numbers` で番号を省略できる。3次元では自動選択した視点を `--angle 35 25` のように方位角・仰角（度）で変更できる。Pythonでは `numbers=False`、`angle=(35, 25)` を指定する。
- 25残基の900試行と厳密解を保存済みなら、`uv run python -m scripts.plot_folds` で6配列の一覧と未到達配列の比較図を作れる。`rsvg-convert` が使える環境では `--png` を付けると3倍の解像度のPNGも保存する。図は `output/folds/` に置き、Git管理から除外する。

## 接触数計算とNumbaによる高速化

[高速化前後の検証結果](docs/acceleration_results.md) に新旧の局所探索の比較をまとめた。`src.main`、`src.benchmark`、`src.experiment`、`src.experiment_summary` は `--backend` で計算方法を選べる。

| backend | 処理 |
|---|---|
| `numba`（既定） | 格子の占有状態を配列で管理して採点し、最初改善法の回転候補の列挙もJITコンパイルする |
| `python` | 座標の集合を使って各残基の隣接点を調べる |
| `reference` | 高速化前と同じ全ペア比較を行う |

実験用の配列はすべてNumbaの対象。65残基以上や標準の実験配列と異なる整数型などでは、格子のメモリ使用量や整数の範囲を考慮してPython版を使う。実験時間にはコンパイルを含めない。高速化前の予備実験を再現する `src.pilot` と `src.search_pilot` は従来の計算方法を使う。

## Google Colab で実行する

[hp_ga_colab.ipynb](notebooks/hp_ga_colab.ipynb) を [Google Colab](https://colab.research.google.com/) にアップロードし、CPUランタイムで「すべてのセルを実行」を選ぶ。Python 3.11 以上と NumPy を使用する。必要なソースを同梱しているため、リポジトリの取得や認証トークンの設定は不要。

| 設定欄の `TASK` | 実行内容 |
|---|---|
| `smoke` | 2次元・3次元の各3手法を8残基・10個体・3世代で確認する |
| `benchmark`（初期値） | [予備実験と同じ3次元・48残基](docs/search_pilot_results.md#5-colabを使う判断) でダーウィンと新旧の2手法を10世代ずつ実行する。接触数と採点回数を照合し、高速化前のローカル予備実験に対する速度比を表示する。繰り返し回数は `REPEATS` で選ぶ |
| `experiment` | `FIRST_SEED` から `LAST_SEED` までを両端含めて実行する。初期設定は100のみで18試行。100～129で全540試行 |
| `summary` | 全540試行を再検査してCSVとSVGを作成する。全件完了時にも自動で集計する |

本実験は `SEARCH = "first-improvement"` で新方式、`"fixed"` で従来方式になる。従来の時間制限と200世代の両方を満たすまで実行する。速度測定以外では設定した方式を使う。

Numbaを読み込めない場合はノートブックがランタイム内にインストールする。本実験と集計のときにGoogle Driveへの接続を許可する。マイドライブの `HP_GA/output/numba/<探索方式>/experiment/` に試行別の圧縮JSON、1つ上の階層にCSVとSVGを保存する。同じ保存先を複数のランタイムから同時に使わない。

**切断後は同じ設定で上から再実行する。** 完了済みの試行を照合してスキップし、途中の試行は直近の保存世代の次から再開する。途中保存は探索時間が300秒進むごとの世代末に行う。途中保存がなければその試行だけ最初から行う。保存・切断中の時間を計算時間から除く。新方式のCSVでは `resumes` が再開回数、`cpu` が開始時のCPU、`environment_changed` が試行内での記録環境の変化を示す。時間比較では試行間のCPUの違いにも注意する。

同梱ソースを更新する場合は、プロジェクトのルートで `uv run python scripts/build_colab.py` を実行してノートブックを再生成する。

## ローカルでの実行方法

Python 3.14、NumPy、Numbaを使用する。プロジェクトのルートで次のコマンドを実行すると、uv が仮想環境を準備する。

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

## 局所探索の切り替え

[新旧の局所探索を比べた予備実験](docs/search_pilot_results.md) に、90試行の品質と所要時間、本実験の見積もりをまとめた。

[文献メモ第4節](docs/hp_ga_literature.md#4-実験をどう分けるか) に沿い、同じ末尾回転を使う2方式を選べる。ボールドウィンとラマルクの継承方法は従来どおりで、ダーウィンはどちらの指定でも局所探索を省く。

- `--local-search fixed`（ローカルの既定）はランダムに10回試す。`--local-steps` で回数を指定できる。従来の予備実験と本実験はこの方式を使った。
- `--local-search first-improvement` は支点、回転平面、角度の順に調べ、接触数が増えた最初の候補を採用する。改善のたびに先頭から調べ直し、全指定を一巡して改善がなければ終了する。回数制限は設けない。

両方式とも同点・悪化・重複を棄却する。新方式が保証するのは、終了時の学習後の構造から末尾回転1手で接触数を増やせないこと。複数手の同点移動や部分鎖の再配置で改善する可能性はある。時間比較で T 秒までに記録された途中の解は、まだ全回転を確認していないことがある。

同じ初期集団で試す例。出力先を分けて、最良接触数と採点回数、所要時間を比較する。

```powershell
uv run src/main.py --dimension 3 --length 20 --population 20 --generations 5 --seed 0 --mode all --local-search fixed --output output/local_search/fixed.json
uv run src/main.py --dimension 3 --length 20 --population 20 --generations 5 --seed 0 --mode all --local-search first-improvement --output output/local_search/first.json
```

## 結果の読み方

`contacts` は実行中に見つけた最大接触数。`first_best_generation` と `first_best_seconds` はその値を初めて得た世代と経過秒数を示す。初期集団は第0世代とし、計測は初期集団の生成後、最初の評価直前に開始する。既定では指定世代まで実行する。

`--output` を指定すると、JSON の `results` に手法別の結果を保存する。同じパスを指定すると上書きする。

- `best_points` は最良構造の座標列。ボールドウィンでも、発見した改善後の構造を保存する。
- `improvements` は最良値を更新した時点の接触数、座標、世代、経過秒、累積評価回数。目標値への初到達は、接触数が目標以上になる最初の記録から求める。
- `history` は世代ごとの記録。`before` と `after` は個体ごとの局所探索前後の接触数。第1世代以降の先頭はエリートで、前の世代の評価結果を引き継ぐ。評価回数には無効な局所探索候補を含む。

## 時間と世代数をそろえた比較

`--seconds` を指定すると、指定時間と指定世代の両方を満たした世代末で終了する。例えば次のコマンドは、3次元・20残基の21秒以内の最良解と第200世代までの最良解を個別に保存する。

```powershell
uv run src/main.py --dimension 3 --length 20 --mode all --seed 100 --generations 200 --seconds 21 --output output/comparison.json
```

JSON の `comparison.by_time` と `comparison.by_generation` がそれぞれの比較点での記録。各試行の終了時点の `best_contacts` には時間や世代の比較点より後の改善も含まれる。

### 本実験の実行と集計

**高速化後の新旧比較** は、20・36・48残基の順に2次元で2・2・4秒、3次元で3・8・18秒を共通の比較時刻にする。各条件の200世代の所要時間を予備実験の手法ごとに中央値で比べ、最大値を秒単位で切り上げた。[全1,080試行の報告書](docs/numba_experiment_results.md) を参照。

```powershell
uv run python -m src.experiment --local-search both
uv run python -m src.compare_search --pilot output/speed_check/verified_numba.csv
```

`both` はシードごとに実行順を入れ替え、従来の10回探索と最初改善法を各540試行実行する。再開時は同じコマンドを使う。集計では両方式の全記録を検証し、`output/numba/` 以下に各方式の集計と、両方式を比較した `comparison.csv` と `wins.svg` を作る。高速化前後の予備実験データが手元にない場合は `--pilot` とその引数を省略できる。

### 高速化前の実験を再現する

図（SVG）と試行別データ（CSV）は、Git管理外の `output/` に保存する。GitHub上では本文と表を参照できる。図とCSVを手元で確認するには、以下の手順で生成してからローカルで報告書を開く。予備実験のCSVは[予備実験の再現手順](docs/pilot_results.md#5-再現方法と検証)で生成できる。

```powershell
uv run python -m src.experiment --backend reference
uv run python -m src.experiment_summary --backend reference
```

1つ目のコマンドは[予備実験の条件案](docs/pilot_results.md) で540試行を順番に実行する。設定と結果を `output/experiment/` に試行ごとの圧縮JSONで保存する。同じコマンドを再実行すると、保存済みの条件を照合し、未完了の試行から再開する。新たに測定する場合は `--output` に別フォルダを指定する。

2つ目は全記録を検査し、[試行別CSV](output/experiment_runs.csv) と収束曲線・累積到達率の図を更新する。記録の場所は `--input`、集計先は `--output` で変更できる。[本実験の報告書](docs/experiment_results.md) と [局所探索の実装レビュー](docs/local_search_review.md) も参照。

### 高速化版を1方式ずつ実行する

高速化版の出力先は `output/numba/fixed/` と `output/numba/first-improvement/`。次の例は短い速度測定、シード100の本実験、全シード完了後の集計の順。全540試行には `--last-seed 129` を指定する。

```powershell
uv run python -m src.benchmark
uv run python -m src.experiment --local-search first-improvement --first-seed 100 --last-seed 100 --checkpoint-seconds 300
uv run python -m src.experiment_summary --local-search first-improvement
```

## テスト

```powershell
uv run python -m unittest discover -s tests -v
```
