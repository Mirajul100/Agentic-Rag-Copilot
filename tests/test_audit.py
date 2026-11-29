import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.services import audit


class AuditStorageTests(unittest.TestCase):
    def test_write_audit_persists_record_and_releases_database(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "audit.db"
            settings = SimpleNamespace(audit_db_path=str(db_path))
            with patch.object(audit, "settings", settings):
                audit.write_audit("test question", "private_kb", ["retrieved"])

            with closing(sqlite3.connect(db_path)) as connection:
                row = connection.execute(
                    "SELECT question, source_used, trace_json FROM query_audit"
                ).fetchone()

        self.assertEqual(
            row,
            ("test question", "private_kb", json.dumps(["retrieved"])),
        )


if __name__ == "__main__":
    unittest.main()
