"""HP モデルの 3 次元 GA。共通の比較用コマンドを 3 次元で実行する。"""

if __package__:
    from .hp_ga import GeneticAlgorithm, HP3D as HP, Mode
    from .main import main
else:
    from hp_ga import GeneticAlgorithm, HP3D as HP, Mode
    from main import main

__all__ = ["GeneticAlgorithm", "HP", "Mode"]

if __name__ == "__main__":
    main(dimension=3)
