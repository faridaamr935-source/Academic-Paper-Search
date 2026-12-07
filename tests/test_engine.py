import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocess import preprocess
from search_engine import SearchEngine

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "papers.json")


def ids(results):
    return [p["id"] for p, _ in results]


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = SearchEngine.from_json(DATA)

    def test_preprocess(self):
        self.assertEqual(preprocess("The Managing of Retrieval Systems"), ["manag", "retriev", "system"])

    def test_boolean_and_or_not(self):
        a = set(ids(self.e.search("bm25 AND normalization", "boolean", top_k=99)))
        self.assertEqual(a, {1, 9, 19})
        o = set(ids(self.e.search("recall OR precision", "boolean", top_k=99)))
        self.assertTrue({6, 5, 24} <= o or {6, 5} <= o)
        n = set(ids(self.e.search("bm25 AND NOT length", "boolean", top_k=99)))
        self.assertNotIn(9, n)
        self.assertIn(18, n)  # mentions BM25 but not 'length'

    def test_parentheses_and_implicit_and(self):
        r = set(ids(self.e.search("(bm25 OR tf-idf) normalization", "boolean", top_k=99)))
        self.assertIn(9, r)
        self.assertEqual(set(ids(self.e.search("bm25 normalization", "boolean", top_k=99))),
                         set(ids(self.e.search("bm25 AND normalization", "boolean", top_k=99))))

    def test_phrase(self):
        r = ids(self.e.search('"inverted index"', "boolean", top_k=99))
        self.assertIn(4, r)
        self.assertNotIn(1, r)
        self.assertEqual(ids(self.e.search('"index inverted"', "boolean")), [])

    def test_truncation(self):
        r = set(ids(self.e.search("manage*", "boolean", top_k=99)))
        self.assertIn(7, r)    # "manage, manager and management"
        self.assertIn(21, r)   # "Managing Research Data"

    def test_field_search(self):
        r = ids(self.e.search("haddad", "boolean", field="author", top_k=99))
        self.assertEqual(set(r), {1, 9, 19})
        r = ids(self.e.search("author:haddad AND title:tuning", "boolean"))
        self.assertEqual(r, [19])
        r = ids(self.e.search('abstract:"consecutive positions"', "boolean"))
        self.assertEqual(r, [4])

    def test_year_filter(self):
        r = self.e.search("bm25", "bm25", year_from=2021, top_k=99)
        self.assertTrue(r and all(p["year"] >= 2021 for p, _ in r))
        r = self.e.search("retrieval", "boolean", year_from=2018, year_to=2019, top_k=99)
        self.assertTrue(all(2018 <= p["year"] <= 2019 for p, _ in r))

    def test_bm25_ranks_relevant_first(self):
        r = ids(self.e.search("bm25 parameters k1 b", "bm25"))
        self.assertEqual(r[0], 19)

    def test_tfidf_ranks_relevant_first(self):
        r = ids(self.e.search("cosine similarity normalization", "tfidf"))
        self.assertEqual(r[0], 24)

    def test_scores_sorted_and_positive(self):
        for m in ("tfidf", "bm25"):
            s = [sc for _, sc in self.e.search("retrieval models evaluation", m, top_k=99)]
            self.assertEqual(s, sorted(s, reverse=True))
            self.assertTrue(all(x > 0 for x in s))

    def test_k1_b_change_scores(self):
        a = self.e.search("bm25 length", "bm25", b=0.0)
        b = self.e.search("bm25 length", "bm25", b=1.0)
        self.assertNotEqual([round(s, 6) for _, s in a], [round(s, 6) for _, s in b])

    def test_bad_query_raises(self):
        with self.assertRaises(ValueError):
            self.e.search("(bm25 AND", "boolean")


if __name__ == "__main__":
    unittest.main()
