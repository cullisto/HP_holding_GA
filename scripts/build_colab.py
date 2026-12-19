"""リポジトリの実装から、単独で実行できる Colab ノートブックを作成する。"""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/hp_ga_colab.ipynb"
MODULES = ("hp_scoring", "hp_numba", "hp_ga", "main", "pilot_summary", "experiment",
           "experiment_plots", "experiment_summary", "benchmark")


def setup():
    lines = ['''#@title 実験コードの準備（このノートブックに同梱）
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

if sys.version_info < (3, 11):
    raise RuntimeError("Python 3.11 以上を選択してください")
if subprocess.run([sys.executable, "-c", "import numba"], capture_output=True).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "numba"], check=True)
subprocess.run([sys.executable, "-c", "import numba"], check=True)
work = Path(tempfile.mkdtemp(prefix="hp_ga_"))
src = work / "src"
src.mkdir()
(src / "__init__.py").touch()
''']
    for module in MODULES:
        source = (ROOT / "src" / f"{module}.py").read_text(encoding="utf-8")
        if "'''" in source:
            raise ValueError(f"Unsupported triple quote in {module}")
        lines.append(f"(src / '{module}.py').write_text(r'''{source}''', encoding='utf-8')\n")
    lines.append('''
def execute(module, *args):
    command = [sys.executable, "-X", "utf8", "-u", "-m", "src." + module, *map(str, args)]
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8") as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        except KeyboardInterrupt:
            process.terminate()
            raise

print(f"Python {platform.python_version()} / NumPy {np.__version__}")
print("準備完了", work)
''')
    return "".join(lines)


def build():
    cells = []

    def cell(name, text, *, markdown=False, form=False):
        metadata = {"id": name}
        item = dict(id=name, metadata=metadata, source=text.strip().splitlines(keepends=True),
                    cell_type="markdown" if markdown else "code")
        if not markdown:
            item.update(execution_count=None, outputs=[])
        if form:
            metadata["cellView"] = "form"
        cells.append(item)

    cell("intro", """
# HP格子モデルのGA実験 ｜ 最初改善法
CPUで実行する。ソースは同梱済み。Numbaを読み込めない場合だけランタイムにインストールする。**初回は設定を変えずに「すべてのセルを実行」** すると、3次元・48残基の速度を測り、ローカルの予備実験と照合する。速度測定にはDriveを使わない。

| 処理 | 実行内容 |
|---|---|
| smoke | 2次元・3次元 × 3手法を小規模に動作確認 |
| benchmark | ダーウィンと、新旧のボールドウィン・ラマルクを各10世代実行。速度比の基準は高速化前のローカル予備実験 |
| experiment | 指定したシードの本実験を実行または再開。結果はGoogle Driveに保存 |
| summary | 全540試行を検査し、試行別CSVとSVGを作成 |

本実験を開始するには処理を **experiment** に変更する。最初はシード100のみ（18試行）。全件は100～129。終了シードも含む。1方式540試行の制限時間の合計は55分30秒。実際の所要時間には200世代までの追加計算や保存も含まれる。
""", markdown=True)
    cell("settings", '''
#@title 1. 処理と範囲を選択
TASK = "benchmark" #@param ["smoke", "benchmark", "experiment", "summary"]
REPEATS = 3 #@param {type:"integer"}
FIRST_SEED = 100 #@param {type:"integer"}
LAST_SEED = 100 #@param {type:"integer"}
SEARCH = "first-improvement" #@param ["first-improvement", "fixed"]
if TASK not in ("smoke", "benchmark", "experiment", "summary"):
    raise ValueError(TASK)
if SEARCH not in ("first-improvement", "fixed"):
    raise ValueError(SEARCH)
if TASK == "experiment" and not 100 <= FIRST_SEED <= LAST_SEED <= 129:
    raise ValueError("シードは100～129で、開始≦終了としてください")
print(TASK, "両方式" if TASK == "benchmark" else SEARCH)
''', form=True)
    cell("parameters", """
REPEATS は速度測定の繰り返し数。速度測定は両方式を対象とし、Numbaの初回コンパイルを含む準備時間を分けて表示する。SEARCH はその他の処理に使い、従来の10回探索は fixed を選択する。

**本実験の条件**　正方格子・単純立方格子、20・36・48残基、ダーウィン・ボールドウィン・ラマルク、100個体、交叉率0.8、突然変異率0.2。200世代と制限時間（2Dは2・2・4秒、3Dは3・8・18秒）の両方を満たすまで実行し、両時点の最良解を記録する。秒数は高速化後のローカル予備実験から決めた。
""", markdown=True)
    cell("setup", setup(), form=True)
    cell("quick", '''
#@title 2. 動作確認または速度測定
if TASK == "smoke":
    for dim in (2, 3):
        execute("main", "--dimension", dim, "--length", 8, "--population", 10,
                "--generations", 3, "--mode", "all", "--local-search", SEARCH)
elif TASK == "benchmark":
    execute("benchmark", "--repeats", REPEATS)
''')
    cell("resume", """
## 3. 本実験と集計
experiment と summary では、接続時にGoogle Driveへのアクセスを許可する。保存先はマイドライブの **HP_GA/output/numba/探索方式/** 。高速化前の結果とは分けて保存する。1つの保存先には同時に複数のランタイムから書き込まない。

- 切断後は同じアカウント・方式・シード範囲で上から再実行する。完了済みの試行は読み飛ばす。未完了なら探索時間が約300秒進むごとの世代末から再開する。最初の途中保存より前ならその試行の先頭からやり直す。
- ログの saved は保存済み世代。完了行には順に試行番号、試行名、制限時間内の接触数、200世代時点の接触数、終了世代、計算時間を表示する。
- シード100が終わったら LAST_SEED を129に広げてもよい。540件そろったら summary で再集計できる。新方式のCSVで環境変更や再開の有無を確認する。速度比較には同じCPU環境を推奨する。
""", markdown=True)
    cell("drive", '''
#@title Drive接続・実行・進捗確認
if TASK in ("experiment", "summary"):
    from google.colab import drive
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive/HP_GA/output/numba") / SEARCH
    runs = root / "experiment"
    print("保存先", root)
    if TASK == "experiment":
        execute("experiment", "--local-search", SEARCH, "--output", runs,
                "--first-seed", FIRST_SEED, "--last-seed", LAST_SEED,
                "--checkpoint-seconds", 300)
    complete = len(list(runs.glob("*.json.gz")))
    print(f"保存済み {complete}/540 試行")
    if complete == 540 or TASK == "summary":
        if complete != 540:
            raise RuntimeError("全540試行がそろってから集計してください")
        execute("experiment_summary", "--local-search", SEARCH, "--input", runs, "--output", root)
        print("集計完了", root / "experiment_runs.csv")
        from IPython.display import SVG, display
        for axis in ("generation", "time"):
            display(SVG(filename=str(root / f"experiment_contacts_{axis}.svg")))
''')
    return dict(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "colab": {"name": NOTEBOOK.name, "provenance": []},
    }, nbformat=4, nbformat_minor=5)


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8", newline="\n")
    print(NOTEBOOK)
