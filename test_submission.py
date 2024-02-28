import unittest
import pandas as pd
from check_submission import validate


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.sample = pd.DataFrame({'id': [9, 5], 'NObeyesdad': ['A', 'B']})

    def check(self, result):
        validate(result, self.sample, [5, 9], {'A', 'B'})

    def test_sample_order(self):
        self.check(self.sample)

    def test_invalid_rows(self):
        s = self.sample
        for bad in [s.iloc[::-1], s.iloc[:1], s.assign(id=[9, 9]), s.assign(id=[9, 7]),
                    s.assign(NObeyesdad=['A', None]), s.assign(NObeyesdad=['A', 'C']),
                    s.rename(columns={'NObeyesdad': 'label'}), s.assign(extra=0)]:
            with self.subTest(example=bad.to_dict()), self.assertRaises(ValueError):
                self.check(bad)


if __name__ == '__main__':
    unittest.main()
