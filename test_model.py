import unittest
from model import FEATURES, compare, score, synthetic_transactions, train

class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, cls.clusters, cls.test_x, cls.test_y = train()

    def test_scoring_and_evaluation(self):
        transactions = synthetic_transactions(count=12)[FEATURES]
        scores = score(transactions, self.models, 0.3)
        self.assertEqual(len(scores), 12)
        self.assertTrue(scores["Neural network probability"].between(0, 1).all())
        summary, matrices = compare(self.models, self.test_x, self.test_y, 0.3)
        self.assertEqual(len(summary), 2)
        for matrix in matrices.values():
            self.assertEqual(matrix.to_numpy().sum(), len(self.test_y))
        self.assertEqual(len(self.clusters.predict(transactions)), 12)

    def test_rejects_bad_columns_and_values(self):
        frame = synthetic_transactions(count=3)[FEATURES]
        with self.assertRaises(ValueError):
            score(frame.drop(columns="amount"), self.models, 0.3)
        with self.assertRaises(ValueError):
            score(frame.assign(hour=24), self.models, 0.3)

if __name__ == "__main__":
    unittest.main()
