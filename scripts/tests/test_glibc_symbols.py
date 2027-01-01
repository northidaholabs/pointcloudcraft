"""Unit tests for scripts/check_glibc_symbols.py (issue #127)."""

from __future__ import annotations

import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "check_glibc_symbols.py"
SPEC = importlib.util.spec_from_file_location("check_glibc_symbols", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


V141_OBJDUMP = """
pointcloudcraft:     file format elf64-x86-64

DYNAMIC SYMBOL TABLE:
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.2.5) memcpy
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.34) dlopen
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.38) __isoc23_sscanf
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.39) pidfd_getpid
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.43) acosf
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.43) atan2f
"""

COMPAT_OBJDUMP = """
pcc:     file format elf64-x86-64

DYNAMIC SYMBOL TABLE:
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.2.5) memcpy
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.17) clock_gettime
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.34) pthread_create
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.35) _dl_find_object
"""


class GlibcSymbolCheckTests(unittest.TestCase):
    def test_v141_symbols_fail_against_235(self) -> None:
        versions = MOD.parse_glibc_versions(V141_OBJDUMP)
        violations = MOD.find_glibc_violations(versions, (2, 35, 0))
        labels = [label for label, _ in violations]
        self.assertEqual(labels, ["GLIBC_2.38", "GLIBC_2.39", "GLIBC_2.43"])
        self.assertEqual(dict(violations)["GLIBC_2.43"], ["acosf", "atan2f"])
        self.assertEqual(dict(violations)["GLIBC_2.39"], ["pidfd_getpid"])
        self.assertEqual(dict(violations)["GLIBC_2.38"], ["__isoc23_sscanf"])

    def test_compatible_symbols_pass_235(self) -> None:
        versions = MOD.parse_glibc_versions(COMPAT_OBJDUMP)
        self.assertEqual(MOD.find_glibc_violations(versions, (2, 35, 0)), [])
        self.assertEqual(MOD.max_numeric_glibc(versions), "GLIBC_2.35")

    def test_glibc_private_is_rejected(self) -> None:
        sample = "00000000 DF *UND* 00000000 (GLIBC_PRIVATE) __internal_sym\n"
        versions = MOD.parse_glibc_versions(sample)
        violations = MOD.find_glibc_violations(versions, (2, 35, 0))
        self.assertEqual(violations, [("GLIBC_PRIVATE", ["__internal_sym"])])

    def test_cli_checks_both_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_gui = Path(tmp) / "pointcloudcraft"
            p_cli = Path(tmp) / "pcc"
            p_gui.write_bytes(b"")
            p_cli.write_bytes(b"")

            # Both pass.
            stdout = io.StringIO()
            with (
                mock.patch.object(MOD, "run_objdump", side_effect=[COMPAT_OBJDUMP, COMPAT_OBJDUMP]),
                redirect_stdout(stdout),
            ):
                rc = MOD.main(["--max-glibc", "2.35", str(p_gui), str(p_cli)])
            self.assertEqual(rc, 0)
            self.assertIn("pointcloudcraft", stdout.getvalue())
            self.assertIn("pcc", stdout.getvalue())

            # Second binary fails -> non-zero exit naming the second binary.
            stderr = io.StringIO()
            with (
                mock.patch.object(MOD, "run_objdump", side_effect=[COMPAT_OBJDUMP, V141_OBJDUMP]),
                redirect_stderr(stderr),
            ):
                rc = MOD.main(["--max-glibc", "2.35", str(p_gui), str(p_cli)])
            self.assertEqual(rc, 1)
            self.assertIn(str(p_cli), stderr.getvalue())
            self.assertIn("GLIBC_2.43", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
