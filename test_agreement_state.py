import unittest

from agreement_state import apply_events


class AgreementStateTests(unittest.TestCase):
    def test_unaccepted_repeat_preserves_confirmation(self):
        original = apply_events([], [("Atlas", "Spruce", "A", "B", "C", 1, 2)])
        for status in ("P", "R"):
            with self.subTest(status=status):
                repeated = ("Atlas", "Spruce", "A", "B", status, 3, 4)
                self.assertEqual(apply_events(original, [repeated]), original)

    def test_confirmed_replacement_supersedes_original(self):
        events = [
            ("Atlas", "Spruce", "A", "B", "C", 1, 2),
            ("Atlas", "Elm", "A", "B", "C", 3, 4),
        ]
        rows = apply_events([], events)
        self.assertEqual({row[1]: row[4] for row in rows}, {"Spruce": "S", "Elm": "C"})


if __name__ == "__main__":
    unittest.main()
