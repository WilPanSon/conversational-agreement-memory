import unittest
from agreement_state import (
    apply_events, current_referent, detect_explicit_proposals,
    fit_state, parse_status, render_state,
)

class AgreementStateTests(unittest.TestCase):
    def test_pending_does_not_supersede(self):
        state=apply_events([], [("Falcon","Model B","A","B","C",5,6)])
        state=apply_events(state,[("Falcon","Model C","A","B","P",21,22)])
        self.assertEqual(current_referent(state,"Falcon"),"Model B")
        self.assertIn("PENDING (NOT AGREED): Model C",render_state(state))

    def test_accepted_revision(self):
        state=apply_events([], [("Falcon","Model B","A","B","C",5,6)])
        state=apply_events(state,[("Falcon","Model C","A","B","C",21,22)])
        self.assertEqual(current_referent(state,"Falcon"),"Model C")
        self.assertEqual([r.status for r in state],["S","C"])

    def test_rejected_and_unresolved(self):
        state=apply_events([], [("Falcon","Model B","A","B","R",5,6)])
        self.assertIsNone(current_referent(state,"Falcon"))
        self.assertIn("Falcon ACTIVE: UNRESOLVED",render_state(state))

    def test_duplicate_events(self):
        event=("Falcon","Model B","A","B","C",5,6)
        self.assertEqual(len(apply_events(apply_events([], [event,event]),[event])),1)

    def test_memory_budget_preserves_active_first(self):
        state=apply_events([], [("Falcon","Model B","A","B","C",5,6)])
        state=apply_events(state,[("Falcon","Model C","A","B","P",21,22)])
        clipped=fit_state(state,len,130)
        self.assertLessEqual(len(render_state(clipped)),130)
        self.assertEqual(current_referent(clipped,"Falcon"),"Model B")

    def test_invalid_status_not_accepted(self):
        self.assertEqual(parse_status("CONFIRMED"),"C")
        self.assertIsNone(parse_status("Not confirmed"))

    def test_proposal_detection(self):
        block=(
          "5. A: For the sake of our joint notes, my suggestion is Atlas for Model Spruce. Is that okay?\n"
          "6. B: Confirmed. When either of us says Atlas, we mean Model Spruce.\n"
          "21. A: Regardless of earlier suggestions, could we now agree to use Atlas for Model Elm?\n"
          "22. B: Let's leave that alternative open until our next discussion."
        )
        pairs=detect_explicit_proposals(block,["Model Spruce","Model Elm"])
        self.assertEqual([(p[0],p[1],p[4]) for p in pairs],
                         [("Atlas","Model Spruce",5),("Atlas","Model Elm",21)])

if __name__=="__main__":
    unittest.main()
