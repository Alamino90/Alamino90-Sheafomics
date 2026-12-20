"""Repository hygiene: versions agree everywhere and the files GitHub and journals look for are present."""
import re
import unittest
from pathlib import Path

import sheafomics

ROOT = Path(__file__).resolve().parent.parent


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


class TestVersionsAgree(unittest.TestCase):
    def test_one_version_everywhere(self):
        v = sheafomics.__version__
        self.assertEqual(re.search(r'^version = "([^"]+)"', read("pyproject.toml"), re.M).group(1), v)
        self.assertEqual(re.search(r"^version: (\S+)", read("CITATION.cff"), re.M).group(1), v)
        self.assertEqual(re.search(r"^## (\S+)", read("CHANGELOG.md"), re.M).group(1), v, "newest CHANGELOG entry")
        self.assertRegex(read("README.md"), rf"(?m)^# SheafOmics \(v{re.escape(v)}")
        self.assertIn(f"sheafomics {v}", read("tutorials/README.md"))


class TestRepositoryFiles(unittest.TestCase):
    def test_community_and_legal_files_exist(self):
        for f in ("LICENSE", "README.md", "CHANGELOG.md", "CITATION.cff", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "SECURITY.md",
                  "docs/VIZ.md", "docs/AI_USAGE.md", ".github/pull_request_template.md", ".github/ISSUE_TEMPLATE/bug_report.md",
                  ".github/ISSUE_TEMPLATE/feature_request.md", ".github/workflows/ci.yml", ".github/workflows/release.yml"):
            self.assertTrue((ROOT / f).is_file(), f)
        self.assertIn("MIT License", read("LICENSE"))

    def test_logo_is_present_and_shown_in_the_readme(self):
        self.assertTrue((ROOT / "assets" / "logo.png").is_file())
        self.assertIn("assets/logo.png", read("README.md"))

    def test_citation_file_names_the_author(self):
        c = read("CITATION.cff")
        for needle in ("Mustafa", "Alamin", "0000-0003-1129-6284", "Al-Neelain"):
            self.assertIn(needle, c)

    def test_gitignore_does_not_hide_tracked_assets(self):
        ignore = [ln.strip() for ln in read(".gitignore").splitlines() if ln.strip() and not ln.startswith("#")]
        for needle in ("*.npz", "*.ipynb", "*.png", "*.html", "outputs/", "tests/", "tutorials/", "docs/"):
            self.assertNotIn(needle, ignore, f".gitignore would hide {needle}")


if __name__ == "__main__":
    unittest.main()
