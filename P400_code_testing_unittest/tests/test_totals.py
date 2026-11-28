import runpy
import unittest
from pathlib import Path
import pandas as pd

MODULE=runpy.run_path(str(Path(__file__).resolve().parents[1]/"src/main.py"))


class TestFactoryTotals(unittest.TestCase):
    def setUp(self):
        self.data=pd.DataFrame({"factory_id":[2,1,1],"machine_id":[1,1,2],
                                "daily_units_produced":[4,2,3]})

    def test_totals_are_grouped_and_sorted(self):
        result=MODULE["factory_totals"](self.data)
        self.assertEqual(result.to_dict("list"),{"factory_id":[1,2],"daily_units_produced":[5,4]})
        self.assertEqual(self.data.daily_units_produced.tolist(),[4,2,3])

    def test_negative_production_is_rejected(self):
        self.data.loc[0,"daily_units_produced"]=-1
        with self.assertRaises(ValueError):
            MODULE["factory_totals"](self.data)

    def test_duplicate_machine_is_rejected(self):
        with self.assertRaises(ValueError):
            MODULE["factory_totals"](pd.concat([self.data,self.data.iloc[:1]]))


if __name__=="__main__":
    unittest.main()
