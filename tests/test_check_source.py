"""Exercise repository checks using a temporary project, never the real manifest."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_source import check_manifest, check_syntax


class SourceChecksTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "tests").mkdir()
        self.source = self.root / "demo.py"
        self.fixture = self.root / "tests" / "before.py"
        data = b"x = 1\n"
        self.source.write_bytes(data)
        self.fixture.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        self.manifest = {
            "files": [{
                "destination": "demo.py",
                "packaged_sha256": digest,
                "source_sha256": digest,
            }],
            "fixture": {"path": "tests/before.py", "sha256": digest},
        }

    def test_clean_tree(self):
        self.assertEqual(check_syntax(self.root), (2, []))
        self.assertEqual(check_manifest(self.root, self.manifest), [])

    def test_unlisted_script_is_parsed_without_execution(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        (scripts / "valid.py").write_bytes(b"raise RuntimeError()\n")
        (scripts / "broken.py").write_bytes(b"def invalid(\n")
        count, errors = check_syntax(self.root)
        self.assertEqual(count, 4)
        self.assertEqual(len(errors), 1)
        self.assertIn("scripts/broken.py", errors[0])

    def test_changed_source_and_missing_fixture_are_both_reported(self):
        self.source.write_bytes(b"x = 2\n")
        self.fixture.unlink()
        errors = check_manifest(self.root, self.manifest)
        self.assertIn("Changed: demo.py", errors)
        self.assertIn("Missing: tests/before.py", errors)
