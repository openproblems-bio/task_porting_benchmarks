import tempfile
import unittest
from pathlib import Path

from compare_splits import compare, read


class TestSplits(unittest.TestCase):
    def test_same_counts_different_members(self):
        a, b = ("d", "1", "a"), ("d", "1", "b")
        left = {a: "test", b: "val"}
        self.assertEqual(list(compare(left, left)), [])
        self.assertEqual(list(compare(left, {a: "val", b: "test"})),
                         [(*a, "test", "val"), (*b, "val", "test")])

    def test_missing_seed(self):
        key = ("d", "2", "a")
        self.assertEqual(list(compare({}, {key: "test"})), [(*key, "", "test")])

    def test_duplicate_key(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "split.csv"
            source.write_text("dataset,seed,item,split\nd,1,a,test\nd,1,a,train\n")
            with self.assertRaises(ValueError):
                read(source)
