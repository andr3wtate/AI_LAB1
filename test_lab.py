"""Offline unit tests. No weights or network required."""
import json
import unittest

from main import DATA, ROOT, load_questions, metrics
from retrieval import Chunk, chunk_documents, lift, ranked, score_sections, tree, windows


CFG = json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))


class TestRetrieval(unittest.TestCase):
    def test_windows_have_no_redundant_tail(self):
        self.assertEqual(list(windows(10, 6, 2)), [(0, 6), (4, 10)])
        self.assertEqual(list(windows(11, 6, 2)), [(0, 6), (4, 10), (8, 11)])
        with self.assertRaises(ValueError):
            list(windows(10, 4, 4))

    def test_cross_boundary_and_paths(self):
        docs = {
            "5.1": {"title": "alpha", "text": "a b c"},
            "5.1.1": {"title": "beta", "text": "d e f"},
        }
        chunks = chunk_documents(docs, str.split, dict(chunk_tokens=6, overlap=1))
        self.assertEqual(chunks["baseline"][0].sections, ["5.1", "5.1.1"])
        for chunk in chunks["structure"]:
            self.assertEqual(len(chunk.sections), 1)
            self.assertLessEqual(len(chunk.tokens), 6)
        self.assertEqual(chunks["structure"][-1].tokens[:4], ["5.1.1.", "alpha", ">", "beta"])

    def test_maximum_and_unique_ids(self):
        chunks = [Chunk([], ["5.1", "5.2"]), Chunk([], ["5.2"])]
        _, _, final = score_sections("baseline", chunks, [0.2, 0.9], {}, "", CFG)
        self.assertEqual(ranked(final), ["5.2", "5.1"])
        self.assertEqual(final["5.2"], 0.9)

    def test_only_top_four_contribute(self):
        chunks = [Chunk([], ["5.1"])] * 5
        _, scores, _ = score_sections("structure", chunks, [.2, .4, .9, .8, .6], {}, "", CFG)
        self.assertAlmostEqual(scores["5.1"], .9 + .4 + .15 + .05)

    def test_parent_thresholds_and_explicit_exclusion(self):
        scores = {"5.1": .1, "5.1.1": .8, "5.1.2": .6, "5.1.3": .2, "5.1.4": .1}
        kids = tree(scores)
        cfg = dict(CFG, candidate_sections=2)
        self.assertAlmostEqual(lift(scores, kids, "", cfg)["5.1"], .98)
        self.assertEqual(lift(scores, kids, "See §5.1.2.", cfg), scores)
        scores["5.1.5"] = .1
        self.assertEqual(lift(scores, tree(scores), "", cfg), scores)

    def test_no_root_or_recursive_lift(self):
        scores = {"5.1": .1, "5.2": .3, "5.1.1": .2, "5.1.2": .4,
                  "5.1.1.1": .9, "5.1.1.2": .8}
        final = lift(scores, tree(scores), "", CFG)
        self.assertNotIn("5", final)
        self.assertAlmostEqual(final["5.1.1"], 1.14)
        self.assertAlmostEqual(final["5.1"], .46)


class TestEvaluation(unittest.TestCase):
    def test_cutoffs_and_multiple_labels(self):
        ranking = list(range(1, 13))
        self.assertEqual(metrics({5, 6}, ranking), (1, .2))
        self.assertEqual(metrics({6}, ranking), (0, 1 / 6))
        self.assertEqual(metrics({10}, ranking), (0, .1))
        self.assertEqual(metrics({11}, ranking), (0, 0))
        self.assertEqual(metrics({99}, ranking), (0, 0))

    def test_snapshot_and_real_links(self):
        rows = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))["sections"]
        sections = {s["id"]: s for s in rows}
        self.assertEqual(len(rows), len(sections))
        self.assertEqual(len(sections), 49)
        self.assertTrue(all(s["text"] and s["title"] for s in rows))
        qs = load_questions(sections, tree(sections))
        self.assertEqual(len(qs), 30)
        self.assertEqual(len({q["question"] for q in qs}), 30)


if __name__ == "__main__":
    unittest.main()
