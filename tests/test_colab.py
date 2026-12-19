import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.build_colab import NOTEBOOK, build
from src import experiment
from src.experiment_summary import check
from src.hp_ga import GeneticAlgorithm, LocalSearch, Mode, initial_population
from src.main import SEQUENCES


class ColabTest(unittest.TestCase):
    def test_notebook_is_current(self):
        actual = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(actual, build(), "Run python scripts/build_colab.py")
        for cell in actual["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")

    def test_design(self):
        new = list(experiment.cases("first-improvement"))
        self.assertEqual(len(new), 540)
        for (name, meta, settings), (old, previous, _) in zip(new, experiment.cases(), strict=True):
            self.assertEqual(name, old)
            self.assertIsNone(settings["local_steps"])
            self.assertEqual(settings["local_search"], "first-improvement")
            self.assertEqual(meta, dict(previous, local_steps=None, local_search="first-improvement"))
        self.assertNotEqual(experiment.default_output("fixed"),
                            experiment.default_output("first-improvement"))

    def test_checkpoint_replays_identical_search(self):
        population = initial_population(SEQUENCES[8], 3, 8, 101)
        for mode in Mode:
            for search in LocalSearch:
                with self.subTest(mode=mode, search=search):
                    def make_ga():
                        return GeneticAlgorithm(population, max_generations=5, seed=101,
                                                mode=mode, local_search=search)

                    continuous = make_ga()
                    snapshots = []
                    continuous.run_algorithm(checkpoint_seconds=0,
                                             save_checkpoint=lambda s: snapshots.append(json.dumps(s)))
                    resumed = make_ga()
                    resumed.run_algorithm(resume=json.loads(snapshots[2]))
                    for ga in (continuous, resumed):
                        for entry in ga.history + ga.improvements:
                            entry.pop("seconds")
                    self.assertEqual(continuous.checkpoint(), resumed.checkpoint())

    def test_interrupted_run_and_skip(self):
        name, meta, settings = list(experiment.cases("first-improvement"))[1]
        settings.update(max_generations=20, comparison_seconds=0.2)
        meta.update(settings, sequence=SEQUENCES[8], size=6)
        original = experiment.save_record

        def interrupt(path, record):
            original(path, record)
            raise InterruptedError()

        with tempfile.TemporaryDirectory() as folder, patch.object(
                experiment, "cases", return_value=[(name, meta, settings)]):
            def run():
                experiment.run(Path(folder), search="first-improvement", first_seed=100,
                               last_seed=100, checkpoint_seconds=1)

            # 最初の改善から0.1秒刻み。時刻のジャンプは再開時の中断を表す。
            with patch("src.hp_ga.perf_counter", side_effect=iter(i / 10 for i in range(1000))), \
                    patch.object(experiment, "save_record", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    run()
            with patch("src.hp_ga.perf_counter", side_effect=iter(500 + i / 10 for i in range(1000))):
                run()
            path = Path(folder) / f"{name}.json.gz"
            record = experiment.read_record(path, meta)
            legacy = meta.copy()
            del legacy["backend"]
            with self.assertRaisesRegex(ValueError, "Settings mismatch"):
                experiment.read_record(path, legacy)
            check(record)
            self.assertEqual(len(record["sessions"]), 2)
            self.assertLess(record["history"][-1]["seconds"], 10)
            self.assertFalse(list(Path(folder).glob("*.checkpoint.gz")))
            with patch.object(GeneticAlgorithm, "run_algorithm", side_effect=AssertionError):
                run()
            record["history"][0]["evaluations"] = 1
            with self.assertRaises(ValueError):
                check(record)
