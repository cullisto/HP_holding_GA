import gzip
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from src.fold_plot import fold_svg, save_fold, trial_svg


class TestFoldPlot(unittest.TestCase):
    square = [[0, 0], [1, 0], [1, 1], [0, 1]]

    def test_edges_and_labels(self):
        for hp, count in [("HHHH", 1), ("HPPH", 1), ("HHHP", 0)]:
            svg = ET.fromstring(fold_svg(hp, self.square, title="A & B"))
            self.assertEqual(len(svg.findall(".//*[@class='contact']")), count)
            self.assertEqual(len(svg.findall(".//*[@class='backbone']")), 3)
            self.assertEqual(len(svg.findall(".//*[@class='residue']")), 4)

    def test_3d_contacts_before_projection(self):
        coords = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 1, 0]]
        for angle in (None, (35, 20)):
            svg = fold_svg("HHHHH", coords, angle=angle)
            self.assertEqual(svg.count('class="contact"'), 1)
        with self.assertRaises(ValueError):
            fold_svg("HHHHH", coords, angle=(0, 0))

    def test_reject_invalid_folds(self):
        for hp, coords in [("HH", [[0, 0], [0, 0]]), ("HP", [[0, 0], [2, 0]]),
                           ("HPXH", self.square), ("H", self.square)]:
            with self.assertRaises(ValueError):
                fold_svg(hp, coords)

    def test_saved_trial_formats(self):
        meta = dict(dimension=2, sequence="HPPH", mode="darwin", seed=3)
        best = dict(generation=8, contacts=1, points=self.square)
        early = dict(generation=1, contacts=0, points=[[i, 0] for i in range(4)])
        run = dict(improvements=[early, best], comparison=dict(by_time=early, by_generation=best))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as f:
                json.dump(dict(conditions=meta, **run), f)
            self.assertIn("C = 0", trial_svg(path, by="time"))
            self.assertIn("C = 1", trial_svg(path, by="generation"))
            path = Path(tmp) / "run.json"
            path.write_text(json.dumps(dict(**meta, results={"darwin": run})), encoding="utf-8")
            self.assertIn("Gen. 8", trial_svg(path))
            best["contacts"] = 0
            path.write_text(json.dumps(dict(meta=meta, **run)), encoding="utf-8")
            with self.assertRaises(ValueError):
                trial_svg(path)
            out = save_fold("HPPH", self.square, Path(tmp) / "fig" / "test.svg")
            ET.parse(out)
