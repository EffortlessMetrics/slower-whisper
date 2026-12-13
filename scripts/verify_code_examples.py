#!/usr/bin/env python3
"""Check current guides against the project API without executing their examples."""

from __future__ import annotations

import ast
import contextlib
import inspect
import io
import re
import shlex
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GUIDES = (
    "README.md",
    "docs/ADVANTAGE_LAYER_QUICKSTART.md",
    "docs/ARCHITECTURE.md",
    "docs/AUDIO_ENRICHMENT.md",
    "docs/API_QUICK_REFERENCE.md",
    "docs/API_SERVICE.md",
    "docs/CLI_REFERENCE.md",
    "docs/CONFIGURATION.md",
    "docs/CURRENT_STATUS.md",
    "docs/EVENT_ENVELOPE_SPEC.md",
    "docs/FASTER_WHISPER_MIGRATION.md",
    "docs/GPU_SETUP.md",
    "docs/INSTALL.md",
    "docs/INSTALLED_PRODUCT.md",
    "docs/LLM_PROMPT_PATTERNS.md",
    "docs/LLM_SEMANTIC_ANNOTATOR.md",
    "docs/MIGRATION_GUIDE.md",
    "docs/MIGRATION_V2.md",
    "docs/MODEL_CACHE.md",
    "docs/PERFORMANCE.md",
    "docs/POST_PROCESSING.md",
    "docs/PRIVACY.md",
    "docs/PROSODY_QUICK_REFERENCE.md",
    "docs/QUICKSTART.md",
    "docs/QUICKSTART_AUDIO_ENRICHMENT.md",
    "docs/REDACTION.md",
    "docs/releases/PACKAGING.md",
    "docs/releases/RECOVERY.md",
    "docs/STREAMING_ARCHITECTURE.md",
    "docs/STREAMING_API.md",
    "docs/TROUBLESHOOTING.md",
)
REMOVED = re.compile(
    r"(?<![\w-])(?:transcribe_pipeline\.py|audio_enrich\.py|scripts\.(?:audio_enrich|transcribe_pipeline)"
    r"|slower-whisper-enrich|--enrich-config)(?![\w-])"
)
FENCE_OPEN = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")


def fenced_blocks(content: str) -> Iterator[tuple[int, str, str]]:
    """Yield opener line, language and contents, including CommonMark's longer closes."""
    lines = enumerate(content.splitlines(keepends=True), 1)
    for number, line in lines:
        match = FENCE_OPEN.match(line)
        if not match:
            continue
        indent, marker, info = match.groups()
        if marker[0] == "`" and "`" in info:
            continue
        language = info.strip().split(maxsplit=1)[0].lower() if info.strip() else ""
        close = re.compile(r"^ {0,3}" + marker[0] + "{" + str(len(marker)) + r",}[ \t]*$")
        body = []
        for _, line in lines:
            if close.match(line):
                break
            trim = min(len(indent), len(line) - len(line.lstrip(" ")))
            body.append(line[trim:])
        yield number, language, "".join(body)


@dataclass(frozen=True)
class Issue:
    path: Path
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


def current_files(root: Path) -> Iterator[Path]:
    """The archive and named historical release records preserve prior interfaces."""
    yield Path("README.md")
    for directory in ("docs", "examples"):
        for path in sorted((root / directory).rglob("*")):
            if path.suffix not in {".md", ".py", ".sh", ".ipynb", ".rst", ".mjs"}:
                continue
            rel = path.relative_to(root)
            if rel.parts[:2] == ("docs", "archive"):
                continue
            if rel.parts[:2] == ("docs", "releases") and path.name in {
                "FINAL_VERIFICATION_CHECKLIST.md",
                "RELEASE_CHECKLIST_v2.0.0.md",
                "v1.0.0-release-notes.md",
            }:
                continue
            yield rel


def check_removed(path: Path, content: str) -> Iterator[Issue]:
    """Also scan prose, help text, shell fragments and workflow error messages."""
    for number, line in enumerate(content.splitlines(), 1):
        historical = (
            path == Path("docs/MIGRATION_V2.md")
            and line.startswith("| `")
            and line.count("|") >= 3
            and REMOVED.fullmatch(line.split("|", 2)[1].strip().strip("`"))
        )
        if historical:
            # Only the first cell records a removed v1 name. The replacement
            # column, code fences and surrounding instructions remain checked.
            line = line.split("|", 2)[-1]
        for match in REMOVED.finditer(line):
            yield Issue(path, number, f"removed CLI interface {match[0]!r}")


def check_python(path: Path, line: int, snippet: str, exports: dict[str, Any]) -> Iterator[Issue]:
    try:
        tree = ast.parse(snippet)
    except SyntaxError as error:
        yield Issue(path, line + (error.lineno or 1), error.msg)
        return

    names = exports.copy()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "transcription":
            for alias in node.names:
                if alias.name not in exports:
                    yield Issue(path, line + node.lineno, f"unknown public import {alias.name}")
                else:
                    names[alias.asname or alias.name] = exports[alias.name]
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        target = names.get(node.func.id)
        if not callable(target) or any(isinstance(a, ast.Starred) for a in node.args):
            continue
        if any(k.arg is None for k in node.keywords):
            continue
        try:
            signature = inspect.signature(target)
        except (ValueError, TypeError):  # Some extension types lack Python signatures.
            continue
        try:
            signature.bind(*node.args, **{k.arg: k.value for k in node.keywords if k.arg})
        except TypeError as error:
            yield Issue(path, line + node.lineno, f"{node.func.id}() {error}")


def check_cli(path: Path, line: int, code: str, parser: Any) -> Iterator[Issue]:
    """Parse standalone commands only. Never execute a shell or run command handlers."""
    for offset, command in enumerate(code.replace("\\\n", " ").splitlines(), 1):
        if not re.match(r"\s*(?:uv run )?slower-whisper\s", command):
            continue
        try:
            args = shlex.split(command, comments=True)
        except ValueError as error:
            yield Issue(path, line + offset, str(error))
            continue
        args = args[args.index("slower-whisper") + 1 :]
        if not args or any(token in args for token in ("|", "&&", ">", ">>")):
            continue
        output = io.StringIO()
        try:
            with contextlib.redirect_stderr(output), contextlib.redirect_stdout(output):
                parser.parse_args(args)
        except SystemExit as error:
            if error.code != 0:
                yield Issue(path, line + offset, output.getvalue().strip().splitlines()[-1])


def verify(root: Path) -> list[Issue]:
    import transcription
    from transcription.cli import build_parser

    parser = build_parser()
    exports = {name: getattr(transcription, name) for name in transcription.__all__}
    issues = []
    guides = {Path(guide) for guide in GUIDES}
    for path in sorted(guides.union(current_files(root))):
        if not (root / path).is_file():
            issues.append(Issue(path, 1, "guide is missing"))
            continue
        content = (root / path).read_text(encoding="utf-8")
        issues.extend(check_removed(path, content))
        if path not in guides:
            continue
        for line, language, snippet in fenced_blocks(content):
            if language in {"python", "py"}:
                issues.extend(check_python(path, line, snippet, exports))
            if language in {"bash", "sh", "shell"}:
                issues.extend(check_cli(path, line, snippet, parser))
    return issues


def main() -> int:
    # CI invokes this script with -I from a fresh wheel-only environment.
    if not sys.flags.isolated:
        sys.path.insert(0, str(ROOT))
    issues = verify(ROOT)
    for issue in issues:
        print(issue, file=sys.stderr)
    print(
        f"Checked {len(GUIDES)} guides and current documentation and examples. {len(issues)} issues."
    )
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
