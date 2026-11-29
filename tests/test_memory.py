import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.rag.memory import MAX_HISTORY_TURNS, get_recent_history, save_turn


class ConversationMemoryTests(unittest.TestCase):
    def test_history_is_limited_and_isolated_by_session(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = SimpleNamespace(audit_db_path=str(Path(directory) / "audit.db"))
            with patch("app.rag.memory.get_settings", return_value=settings):
                for turn in range(MAX_HISTORY_TURNS + 1):
                    save_turn("session-one", f"question {turn}", f"answer {turn}")
                save_turn("session-two", "private question", "private answer")

                history = get_recent_history("session-one")
                other_history = get_recent_history("session-two")

        self.assertEqual(len(history), MAX_HISTORY_TURNS * 2)
        self.assertEqual(history[0], {"role": "user", "content": "question 1"})
        self.assertEqual(history[-1], {"role": "assistant", "content": f"answer {MAX_HISTORY_TURNS}"})
        self.assertEqual(
            other_history,
            [
                {"role": "user", "content": "private question"},
                {"role": "assistant", "content": "private answer"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
