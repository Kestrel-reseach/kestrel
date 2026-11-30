"""Hardware-free code-constraint helpers shared by Phase 2 runners.

The prefill constrains format and function name only. The compile preflight
mirrors the frozen sandbox's prompt-prefix assembly so candidates that cannot
parse can be skipped without changing the frozen correctness decision.
"""

from __future__ import annotations

import ast
from typing import Any, Callable

ExtractFn = Callable[[dict[str, Any], str], tuple[Any, bool]]
CodeExtractFn = Callable[[str, str | None], str]


def entry_point(item: dict[str, Any]) -> str | None:
    metadata = item.get("metadata") or {}
    value = metadata.get("entry_point") or item.get("entry_point")
    return str(value) if value else None


def code_prefill(item: dict[str, Any]) -> str:
    """Start the assistant turn with a fenced block and the required function name.

    Synthetic code items already carry a ``def`` stub in the user prompt, so
    only the fence is added there to avoid duplicating the signature.
    """
    prompt = str(item.get("prompt", ""))
    ep = entry_point(item)
    if "def " in prompt:
        return "```python\n"
    if ep:
        return f"```python\ndef {ep}("
    return "```python\n"


def full_completion(prefill: str, generated: str) -> str:
    """Restore the forced prefill before scoring the generated continuation."""
    return f"{prefill}{generated}".strip()


def compile_preflight(
    item: dict[str, Any],
    raw: str,
    extract_code: CodeExtractFn,
) -> tuple[str, bool]:
    """Mirror the sandbox's code assembly and return (code_to_run, parses)."""
    code = extract_code(raw, entry_point(item))
    prompt = str(item.get("prompt", ""))
    ep = entry_point(item)
    has_def = (f"def {ep}" in code) if ep else ("def " in code)
    if prompt and not has_def and "def " in prompt:
        lines = code.splitlines()
        first_non_empty = next((line for line in lines if line.strip()), "")
        if first_non_empty and first_non_empty.startswith((" ", "\t")):
            code_to_run = f"{prompt.rstrip()}\n{code}"
        else:
            indented = "\n".join(
                ("    " + line if line.strip() else line) for line in lines
            )
            code_to_run = f"{prompt.rstrip()}\n{indented}"
    else:
        code_to_run = code
    try:
        ast.parse(code_to_run)
        return code_to_run, True
    except Exception:  # noqa: BLE001 - matches the sandbox's SyntaxError guard
        return code_to_run, False


def score_code(
    item: dict[str, Any],
    raw: str,
    extract_answer: ExtractFn,
    extract_code: CodeExtractFn,
) -> tuple[bool, bool, bool]:
    """Return (correct, compile_ok, compile_filtered) without changing scoring."""
    _, compile_ok = compile_preflight(item, raw, extract_code)
    if not compile_ok:
        # The sandbox would reject this before running any test, so skipping it
        # preserves the frozen correctness decision.
        return False, False, True
    _, correct = extract_answer(item, raw)
    return bool(correct), True, False


def compile_summary(records: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "compile_ok": sum(1 for rec in records if rec["compile_ok"]),
        "compile_filtered": sum(1 for rec in records if rec["compile_filtered"]),
    }
