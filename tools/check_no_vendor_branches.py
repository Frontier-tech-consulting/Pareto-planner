#!/usr/bin/env python3
"""Fail if `simulate/`, `planner/`, or `pipeline/` branches on a vendor or an ISA.

Spec 15 gate **G-isa-no-vendor-branch** and Spec 16 gate **G-ir-boundaries**. The property is
architectural: a planning or pipeline IR layer must not know that an NVIDIA card exists, because the day
it does, every new vendor is an edit to the planner instead of a plugin registration. A test that merely
registers a plugin cannot catch a regression here — it proves *extensibility*, which is a different gate —
so this is a static scan.

What counts as a branch (deliberately narrow, so the check is not noisy):

* a comparison or membership test against a vendor string literal that also appears in the target registry
  (``"nvidia"``, ``"amd"``, ``"qualcomm"``, ``"apple"``, ``"intel"``);
* a comparison against an ``ISA`` member (``ISA.CUDA``, ``"cuda"`` on a value known to be an ISA).

What also counts, because each is a branch written in another shape: ``match``/``case`` on a vendor,
a dispatch dict keyed by vendor, and a dotted member chain (``targets.ISA.CUDA``).

What does **not** count: naming a vendor in a docstring, a comment, a log line, or a ``Literal[...]`` type —
those are vocabulary, not behaviour.

Usage::

    uv run python tools/check_no_vendor_branches.py          # exit 1 on a finding
    uv run python tools/check_no_vendor_branches.py --json
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import dataclass
from pathlib import Path

#: Vendors as the target registry spells them. A branch on any of these inside the planner is a seam leak.
VENDORS: frozenset[str] = frozenset({"nvidia", "amd", "qualcomm", "apple", "intel", "aws", "google"})

#: ISA member names, lower-cased, as ``targets/isa.py`` declares them.
ISA_MEMBERS: frozenset[str] = frozenset(
    {"cuda", "rocm", "oneapi", "metal", "vulkan", "sycl", "neon", "avx", "npu", "cpu"}
)

#: Trees where the rule applies. `targets/` and `standards/` are where vendor knowledge *belongs*.
GUARDED_TREES: tuple[str, ...] = (
    "src/paretoplanner/simulate",
    "src/paretoplanner/planner",
    "src/paretoplanner/pipeline",
)

#: Files allowed to branch: the CLI may name a vendor when *rendering* a table it did not derive.
ALLOWED_FILES: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Finding:
    """One branch on a vendor or ISA inside a guarded tree.

    Attributes:
        path: File, relative to the repository root.
        line: Line number of the comparison.
        kind: ``vendor`` or ``isa``.
        value: The literal or member name that was branched on.
        detail: The offending source line, stripped.
    """

    path: str
    line: int
    kind: str
    value: str
    detail: str

    def describe(self) -> str:
        """One-line rendering."""
        return f"{self.path}:{self.line}  {self.kind}={self.value!r}  {self.detail}"


def _constant_str(node: ast.AST | None) -> str | None:
    """The string value of a constant node, lower-cased, or ``None``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.lower()
    return None


def _isa_member(node: ast.AST) -> str | None:
    """``ISA.CUDA``, ``isa.CUDA``, ``targets.ISA.CUDA`` → ``"cuda"``; anything else → ``None``.

    The chain is walked rather than assuming one level, because `targets.ISA.CUDA` is just as much a branch on
    an ISA as the bare name — and an escaping form is how a leak survives a gate.
    """
    if not isinstance(node, ast.Attribute) or node.attr.lower() not in ISA_MEMBERS:
        return None
    # Walk the whole chain: `ISA.CUDA`, `isa.CUDA` and `targets.ISA.CUDA` are the same branch. Checking only
    # the outermost owner missed the dotted form entirely (found by its own negative test).
    chain: list[str] = []
    owner: ast.AST = node.value
    while isinstance(owner, ast.Attribute):
        chain.append(owner.attr.lower())
        owner = owner.value
    if isinstance(owner, ast.Name):
        chain.append(owner.id.lower())
    if "isa" in chain:
        return node.attr.lower()
    return None


def _classify(node: ast.AST) -> tuple[str, str] | None:
    """Classify one operand of a comparison, or return ``None`` when it is not a vendor/ISA reference."""
    member = _isa_member(node)
    if member is not None:
        return ("isa", member)
    literal = _constant_str(node)
    if literal is not None:
        if literal in VENDORS:
            return ("vendor", literal)
        if literal in (ISA_MEMBERS - {"cpu"}):  # "cpu" is a device class too, too noisy to flag
            return ("isa", literal)
    return None


#: Comparison operators that constitute a *branch* on a value. `==`/`!=`/`in`/`not in` decide behaviour.
BRANCH_OPS: frozenset[type[ast.cmpop]] = frozenset(
    {ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Is, ast.IsNot}
)


def scan_source(path: Path, *, root: Path) -> list[Finding]:
    """Return every vendor/ISA branch in one file.

    Args:
        path: File to scan.
        root: Repository root, for the relative path in a finding.

    Returns:
        Findings, in source order.
    """
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    lines = text.splitlines()
    findings: list[Finding] = []
    for node in ast.walk(tree):
        operands: list[ast.AST] = []
        if isinstance(node, ast.Compare) and any(isinstance(op, tuple(BRANCH_OPS)) for op in node.ops):
            operands = [node.left, *node.comparators]
        elif isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp):
            operands = list(node.test.values)
        elif isinstance(node, ast.Match):
            # `match target.vendor: case "nvidia": ...` dispatches on a vendor just as surely as `if`.
            operands = [
                pattern.value
                for case in node.cases
                for pattern in [case.pattern]
                if isinstance(pattern, ast.MatchValue)
            ]
        elif isinstance(node, ast.Dict):
            # `{"nvidia": fn}[target.vendor]` is a dispatch table, i.e. a branch written as data.
            operands = [key for key in node.keys if key is not None]
        for operand in operands:
            classified = _classify(operand)
            if classified is None:
                continue
            kind, value = classified
            findings.append(
                Finding(
                    path=str(path.relative_to(root)),
                    line=node.lineno,
                    kind=kind,
                    value=value,
                    detail=lines[node.lineno - 1].strip()[:100],
                )
            )
    return findings


def scan_tree(root: Path) -> list[Finding]:
    """Scan every guarded tree under ``root``."""
    findings: list[Finding] = []
    for tree_name in GUARDED_TREES:
        tree = root / tree_name
        if not tree.is_dir():
            continue
        for path in sorted(tree.rglob("*.py")):
            if str(path.relative_to(root)) in ALLOWED_FILES:
                continue
            findings.extend(scan_source(path, root=root))
    return findings


def main(argv: list[str] | None = None) -> int:
    """Exit 1 when a guarded tree branches on a vendor or an ISA."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    findings = scan_tree(args.root)
    if args.json:
        print(json.dumps([finding.__dict__ for finding in findings], indent=2))
    else:
        for finding in findings:
            print(finding.describe())
        print(
            f"{len(findings)} vendor/ISA branch(es) in {', '.join(GUARDED_TREES)}"
            if findings
            else f"clean: no vendor/ISA branch in {', '.join(GUARDED_TREES)}",
            file=sys.stdout if not findings else sys.stderr,
        )
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
