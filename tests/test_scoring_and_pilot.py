import unittest
from score_predictions import evaluate
from run_agreement_tests import oracle_events

class ScoringTests(unittest.TestCase):
    def test_missing_and_invalid_count_as_wrong(self):
        gold=[{"id":"x","question_type":"reference_resolution","answer":"UNRESOLVED","condition":"rejected"},
              {"id":"y","question_type":"reference_resolution","answer":"Model B","condition":"accepted"}]
        data=[{"id":"x","entities":["Model B"]},{"id":"y","entities":["Model B"]}]
        rows=[{"id":"x","question_type":"reference_resolution","prediction":"Model B","method":"test"}]
        result=evaluate(gold,data,rows)["test"]
        sc=result["scores"]["reference_resolution / all"]
        self.assertEqual((sc["correct"],sc["expected"]),(0,2))
        self.assertEqual(result["false_agreement_all"],1.0)

    def test_oracle_event_labels(self):
        row={"id":"test","condition":"accepted",
             "evidence_turns":{"initial_proposal":5,"alternative_proposal":21}}
        pairs=[("Falcon","Model B","A","B",5,6,"proposal","reply"),
               ("Falcon","Model C","A","B",21,22,"proposal","reply")]
        self.assertEqual([x[4] for x in oracle_events(row,pairs)],["C","P"])
        row["condition"]="revised"
        self.assertEqual([x[4] for x in oracle_events(row,pairs)],["C","C"])

if __name__=="__main__":
    unittest.main()
