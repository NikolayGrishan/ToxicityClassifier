import unittest

from src.ml.address_pairs import generate_pairs, normalize


class AddressPairTests(unittest.TestCase):
    def test_no_duplicates_or_overlap(self):
        excluded = ["ТЫ УМНИЧКА!", "я тебя ценю", "Козел"]
        pairs = generate_pairs(excluded)
        keys = [normalize(t) for a, b, _ in pairs for t in (a, b)]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(set(keys).isdisjoint(map(normalize, excluded)))
        self.assertNotIn("умничка", keys)
        self.assertNotIn("я ценю", keys)

    def test_same_label_with_and_without_pronoun(self):
        pairs = generate_pairs([])
        self.assertIn(("Умничка", "Ты умничка", 0), pairs)
        self.assertIn(("Я ценю", "Я тебя ценю", 0), pairs)
        self.assertIn(("Дурак", "Ты дурак", 1), pairs)
        self.assertIn(("Я презираю", "Я тебя презираю", 1), pairs)
        self.assertEqual(pairs, generate_pairs([]))
