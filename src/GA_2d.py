"""HP モデルの 2 次元 GA。共通の比較用コマンドを 2 次元で実行する。"""

if __package__:
    from .hp_ga import GeneticAlgorithm, HP2D as HP, Mode
    from .main import main
else:
    from hp_ga import GeneticAlgorithm, HP2D as HP, Mode
    from main import main

__all__ = ["GeneticAlgorithm", "HP", "Mode"]

if __name__ == "__main__":
    main(dimension=2)
