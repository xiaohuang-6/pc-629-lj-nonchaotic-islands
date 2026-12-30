#!/usr/bin/env python3
"""Hygiene, leak, bytecode, math-delimiter, and issue-format checker for PC-629."""
import json
import os
import re
import sys
from pathlib import Path

if not __debug__ or sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
    sys.stderr.write("Refusing optimized execution (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

REPO = Path(__file__).resolve().parent.parent

FORBIDDEN_EXTS = {".pdf", ".tex", ".sty", ".cls", ".bib", ".pyc", ".pyo", ".so", ".o"}
FORBIDDEN_DIRS = {"__pycache__", ".ipynb_checkpoints"}
LEAK_PATTERNS = [
    r"/pscratch/",
    r"/global/homes/",
    r"/global/cfs/",
    r"xhuang6",
    r"m5446",
    r"login0\d",
    r"nid\d{5,}",
    r"answer_keys",
    r"OPENPHYSICS-BENCH CANARY",
    r"\.codex/",
    r"\.gemini/",
]

REQUIRED_18_HEADERS = [
    "### Problem",
    "### Which open part does this address?",
    "### Earlier submissions this builds on",
    "### Result",
    "### Claim",
    "### Checker verdict",
    "### Materials",
    "### AI trajectory",
    "### Sources used",
    "### Tools used",
    "### AI models and settings",
    "### Harness",
    "### Approximate AI working time",
    "### Tokens or cost",
    "### Contributors",
    "### Notes",
    "### Confirmation",
    "### Credit consent",
]


def check_balanced_math(text: str, label: str) -> list[str]:
    errs = []
    # Strip fenced code blocks and inline code spans before scanning math delimiters.
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    stripped = re.sub(r"`[^`\n]*`", "", stripped)
    if re.search(r"^>\s*```math", text, flags=re.M):
        errs.append(f"{label}: contains forbidden '> ```math' blockquote")
    # Count $$ first
    dd = re.findall(r"(?<!\\)\$\$", stripped)
    if len(dd) % 2 != 0:
        errs.append(f"{label}: unbalanced $$ count ({len(dd)})")
    no_dd = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", stripped, flags=re.S)
    singles = re.findall(r"(?<!\\)\$", no_dd)
    if len(singles) % 2 != 0:
        errs.append(f"{label}: unbalanced single $ count ({len(singles)})")
    return errs


def check_repo() -> dict:
    pyc_count = 0
    bad_files = []
    leak_hits = []
    math_errs = []

    for root, dirs, files in os.walk(REPO):
        rpath = Path(root)
        if ".git" in rpath.parts:
            dirs[:] = []
            continue
        for dname in list(dirs):
            if dname in FORBIDDEN_DIRS:
                pyc_count += 1
                bad_files.append(str((rpath / dname).relative_to(REPO)))
        for fname in files:
            fpath = rpath / fname
            rel = str(fpath.relative_to(REPO))
            ext = fpath.suffix.lower()
            if ext in {".pyc", ".pyo"}:
                pyc_count += 1
            if ext in FORBIDDEN_EXTS:
                bad_files.append(rel)
            if ext in {".md", ".py", ".cpp", ".h", ".json", ".csv", ".txt", ".yml", ".yaml"} or fname == "LICENSE":
                if fname == "check_hygiene.py":
                    continue
                content = fpath.read_text(encoding="utf-8", errors="replace")
                for pat in LEAK_PATTERNS:
                    if re.search(pat, content):
                        leak_hits.append({"file": rel, "pattern": pat})
                if ext == ".md":
                    math_errs.extend(check_balanced_math(content, rel))
    return {
        "pyc_count": pyc_count,
        "bad_files": bad_files,
        "leak_hits": len(leak_hits),
        "leak_details": leak_hits,
        "math_errors": math_errs,
    }


def check_issue_body(path: Path) -> list[str]:
    errs = []
    text = path.read_text(encoding="utf-8")
    headers = re.findall(r"^### .*$", text, flags=re.M)
    if headers != REQUIRED_18_HEADERS:
        errs.append(f"Header mismatch: got {len(headers)} headers: {headers}")
    nested = re.findall(r"^(?:####+ |  +### )", text, flags=re.M)
    if nested:
        errs.append(f"Found nested ###/#### headers: {nested}")
    errs.extend(check_balanced_math(text, str(path.name)))
    for pat in LEAK_PATTERNS:
        if re.search(pat, text):
            errs.append(f"Leak pattern in issue body: {pat}")
    return errs


def main() -> int:
    report = check_repo()
    if len(sys.argv) == 3 and sys.argv[1] == "--issue":
        report["issue_errors"] = check_issue_body(Path(sys.argv[2]))
    else:
        report["issue_errors"] = []
    print(json.dumps(report, indent=2))
    ok = (
        report["pyc_count"] == 0
        and len(report["bad_files"]) == 0
        and report["leak_hits"] == 0
        and len(report["math_errors"]) == 0
        and len(report["issue_errors"]) == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
