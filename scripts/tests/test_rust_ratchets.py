"""Unit tests for scripts/check_rust_ratchets.py (issue #131)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "check_rust_ratchets.py"
SPEC = importlib.util.spec_from_file_location("check_rust_ratchets", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class RustRatchetTests(unittest.TestCase):
    def test_excludes_tests_comments_and_strings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "crates"
            src = root / "demo" / "src"
            src.mkdir(parents=True)
            (src / "lib.rs").write_text(
                'fn f() {\n'
                '    // foo.unwrap()\n'
                '    let s = "bar.unwrap() let _ = x;";\n'
                '    let _ = 1;\n'
                '    let _ = s;\n'
                '}\n'
                '#[cfg(test)]\n'
                'mod tests {\n'
                '    fn t() { let _ = Some(1).unwrap(); panic!("boom"); }\n'
                '}\n',
                encoding="utf-8",
            )
            counts = MOD.scan_panic_counts(root)
            self.assertEqual(counts["unwrap"], 0)
            self.assertEqual(counts["panic"], 0)
            self.assertEqual(counts["let_discard"], 2)

    def test_fails_when_exceeding_ceilings(self) -> None:
        violations = MOD.evaluate_ceilings(
            {
                "unwrap": 11,
                "expect": 0,
                "panic": 0,
                "todo": 0,
                "unimplemented": 0,
                "let_discard": 42,
            }
        )
        self.assertEqual(len(violations), 2)
        self.assertTrue(any("unwrap=11 exceeds ceiling 10" in v for v in violations))
        self.assertTrue(any("let_discard=42 exceeds ceiling 41" in v for v in violations))

    def test_passes_at_exact_ceilings(self) -> None:
        violations = MOD.evaluate_ceilings(dict(MOD.PANIC_CEILINGS))
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
