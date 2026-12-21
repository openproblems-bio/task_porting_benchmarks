import unittest

from project_qc import project


def row(method, score, seed="1"):
    return dict(dataset="toy", seed=seed, metric="m", method=method, score=str(score))


class TestProjection(unittest.TestCase):
    def run_rows(self, *rows):
        return list(project(rows, "n", "p", {"m": 2}))

    def test_lower_is_better_and_endpoints(self):
        results = self.run_rows(row("n", 2), row("p", 0), row("a", 0),
                                row("b", 2), row("c", 3))
        self.assertEqual([r[4:6] for r in results],
                         [(1, "inside"), (0, "inside"), (-0.5, "outside")])

    def test_undefined_controls_are_local_to_seed(self):
        results = self.run_rows(row("n", "NA"), row("p", 1), row("a", 0.5),
                                row("n", 0, "2"), row("p", 1, "2"), row("a", 0.5, "2"))
        self.assertEqual([r[5] for r in results], ["undefined_control", "inside"])

    def test_invalid_values(self):
        for n, p, value, status in [(1, 1, 0, "equal_controls"),
                                    (0, 1, "inf", "undefined_score"),
                                    ("", 1, 0, "undefined_control")]:
            result = self.run_rows(row("n", n), row("p", p), row("a", value))
            self.assertEqual(result[0][4:6], ("", status))
        self.assertEqual(self.run_rows(row("a", 3))[0][5], "undefined_control")

    def test_narrow(self):
        self.assertTrue(self.run_rows(row("n", .98), row("p", 1), row("a", .99))[0][-1])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.run_rows(row("a", 1), row("a", 2))


if __name__ == "__main__":
    unittest.main()
