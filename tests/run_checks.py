"""Run all local regression checks from the repository root."""

from pathlib import Path
import sys
import unittest


def main():
    root = Path(__file__).resolve().parents[1]
    suite = unittest.defaultTestLoader.discover(
        str(root / "tests" / "regression"),
        pattern="*_checks.py",
        top_level_dir=str(root),
    )
    if suite.countTestCases() == 0:
        raise RuntimeError("No regression checks discovered")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
