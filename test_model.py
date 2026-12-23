import unittest
from model import prepare, strategies


class SurveyTest(unittest.TestCase):
    def test_labels_preserved(self):
        df = prepare()
        summary = strategies(df)
        self.assertEqual(summary["size"].sum(), len(df))
        self.assertIn("Setting time limits", summary.index)
        self.assertTrue(summary["mean"].between(0, 4).all())
        self.assertEqual(df["Frequency of Procrastination"].unique().size, 5)
