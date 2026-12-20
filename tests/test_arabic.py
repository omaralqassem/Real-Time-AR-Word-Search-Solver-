"""B1 Arabic tests.  Run from the project root:  python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from rtws.arabic import detect_language, make_puzzle, normalize_arabic_word, render_grid, shape_arabic_word, visual_text
from rtws.search import classify_patch_grid, extract_cells_and_features, generate_letter_templates, load_words_from_file, solve_grid


def write_temp(text):
    fd, path = tempfile.mkstemp(suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    return path


class WordsAndText(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_arabic_word("مصفوفة"), "مصفوفه")
        self.assertEqual(normalize_arabic_word("أحمد"), "احمد")
        self.assertEqual(normalize_arabic_word("كَتَبَ"), "كتب")

    def test_words_file(self):
        path = write_temp("كاميرا\nبكسل\nكاميرا\n")
        try:
            self.assertEqual(detect_language(path), "ar")
            self.assertEqual(load_words_from_file(path, "ar"), ["كاميرا", "بكسل"])
        finally:
            os.remove(path)

    def test_shaping(self):
        self.assertEqual(shape_arabic_word("با"), "ﺎﺑ")  # final alef is drawn left of the initial ba
        self.assertEqual(shape_arabic_word("ب"), "ﺏ")
        self.assertEqual(visual_text("CAMERA"), "CAMERA")


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = generate_letter_templates(lang="ar")

    def test_templates(self):
        self.assertEqual(self.bank["matrix"].shape[0], 28 * self.bank["per_letter"])

    def test_dots_help(self):
        letters = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
        grid = [[letters[(r * 10 + c) % 28] for c in range(10)] for r in range(10)]
        patches, holes, aspect, _ = extract_cells_and_features(render_grid(grid, 48), 10, 10, size=self.bank["size"], lang="ar")
        score = lambda dots: sum(a == b for ra, rb in zip(classify_patch_grid(patches, self.bank, holes, aspect, dots, top_k=1)[0], grid) for a, b in zip(ra, rb))
        self.assertGreater(score(True), score(False) + 10)

    def test_solver_finds_words_in_every_rotation(self):
        words, absent = ["كاميرا", "بكسل", "مرشح", "زاويه", "حافه"], "روبوت"
        grid, _ = make_puzzle(words + [absent], size=10, seed=3, absent=[absent])
        img = render_grid(grid, 48)
        for k in range(4):
            res = solve_grid(np.rot90(img, k=k).copy(), 10, 10, words + [absent], self.bank)
            self.assertGreaterEqual(len(res["found"]), 4, f"rotation {k * 90}")
            self.assertIn(absent, res["missing"])


class EnglishUnchanged(unittest.TestCase):
    def test_default_templates(self):
        bank = generate_letter_templates(size=24)
        self.assertEqual(bank["matrix"].shape, (26 * 12, 24 * 24))
        self.assertNotIn("lang", bank)


if __name__ == "__main__":
    unittest.main()
