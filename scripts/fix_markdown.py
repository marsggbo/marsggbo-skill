#!/usr/bin/env python3
"""
fix_markdown.py — Check and auto-fix CommonMark `**...**` bold delimiter boundaries in CJK Markdown.

Why this exists:
In CommonMark (0.29 / 0.30 / 0.31+) and GFM/Jekyll/Obsidian/Typora parsers:
- An opening `**` is left-flanking ONLY IF it is not followed by whitespace, AND either:
    (a) not followed by a punctuation/symbol character, OR
    (b) preceded by whitespace or a punctuation/symbol character.
- A closing `**` is right-flanking ONLY IF it is not preceded by whitespace, AND either:
    (a) not preceded by a punctuation/symbol character, OR
    (b) followed by whitespace or a punctuation/symbol character.

In Chinese prose (which has no spaces between words), patterns like:
  - 尴尬的**“高内存消耗”死循环**   (opening `**` followed by `“` and preceded by CJK `的`)
  - 常驻的**共享专家（Shared）**外加 (closing `**` preceded by `）` and followed by CJK `外`)
  - 降低了**93.72%**的峰值显存      (closing `**` preceded by `%` and followed by CJK `的`)
fail the flanking test and render literal `**` in the output!

Usage:
    python3 fix_markdown.py <file1.md> [file2.md ...] [--check]
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import unicodedata

ASCII_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
BOLD_RE = re.compile(r"(?<!\*)(?<!\\)\*\*(?!\*)(.+?)(?<!\*)(?<!\\)\*\*(?!\*)")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def is_cm_space(ch: str) -> bool:
    if not ch:
        return True  # start/end of line counts as whitespace in CommonMark
    return ch in ("\t", "\n", "\r", "\f", " ") or unicodedata.category(ch) == "Zs"


def is_cm_punct_or_sym(ch: str) -> bool:
    if not ch:
        return False
    if ch in ASCII_PUNCT:
        return True
    return unicodedata.category(ch)[0] in ("P", "S")


def _mask_protected_interiors(line: str) -> str:
    """Mask interiors of inline code spans and inline math while keeping exact string length
    and keeping boundary characters (` and $) intact for flanking inspection."""
    def _mask_code(m: re.Match[str]) -> str:
        s = m.group(0)
        ticks = m.group(1)
        k = len(ticks)
        return ticks + ("X" * (len(s) - 2 * k)) + ticks

    res = re.sub(r"(`+)(.+?)\1", _mask_code, line)
    res = re.sub(r"\$\$(.+?)\$\$", lambda m: "$$" + ("X" * len(m.group(1))) + "$$", res)
    res = re.sub(
        r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)",
        lambda m: "$" + ("X" * len(m.group(1))) + "$",
        res,
    )
    return res


def fix_line(line: str) -> tuple[str, int]:
    masked = _mask_protected_interiors(line)
    matches = list(BOLD_RE.finditer(masked))
    if not matches:
        return line, 0

    out: list[str] = []
    cursor = 0
    fixes = 0

    for m in matches:
        s, e = m.start(), m.end()
        out.append(line[cursor:s])

        raw_inner = line[s + 2 : e - 2]
        inner = raw_inner.strip()
        if not inner:
            out.append(line[s:e])
            cursor = e
            continue

        prev_ch = line[s - 1] if s > 0 else ""
        next_ch = line[e] if e < len(line) else ""
        first_ch = inner[0]
        last_ch = inner[-1]

        need_left_space = (
            is_cm_punct_or_sym(first_ch)
            and not is_cm_space(prev_ch)
            and not is_cm_punct_or_sym(prev_ch)
        )
        need_right_space = (
            is_cm_punct_or_sym(last_ch)
            and not is_cm_space(next_ch)
            and not is_cm_punct_or_sym(next_ch)
        )
        inner_trimmed = inner != raw_inner

        if need_left_space or need_right_space or inner_trimmed:
            fixes += 1

        prefix = " " if need_left_space else ""
        suffix = " " if need_right_space else ""
        out.append(f"{prefix}**{inner}**{suffix}")
        cursor = e

    out.append(line[cursor:])
    return "".join(out), fixes


def fix_markdown_text(text: str) -> tuple[str, int]:
    """Return (fixed_text, num_fixes), preserving YAML front matter, code fences, and $$ blocks."""
    # Preserve YAML front matter at top of file
    fm_prefix = ""
    body = text
    fm_match = re.match(r"\A(---\r?\n.*?\r?\n---\r?\n)", text, re.S)
    if fm_match:
        fm_prefix = fm_match.group(1)
        body = text[fm_match.end() :]

    lines = body.splitlines(keepends=True)
    out_lines: list[str] = []
    total_fixes = 0
    in_fence = False
    fence_marker = ""
    in_math_block = False

    for raw_line in lines:
        # Split trailing newline (\r\n or \n) so '$'/line-end checks don't see '\n' as part of content
        if raw_line.endswith("\r\n"):
            content, nl = raw_line[:-2], "\r\n"
        elif raw_line.endswith("\n"):
            content, nl = raw_line[:-1], "\n"
        else:
            content, nl = raw_line, ""

        fm = FENCE_RE.match(content)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0] * len(marker)
            elif content.lstrip().startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            out_lines.append(raw_line)
            continue

        if in_fence:
            out_lines.append(raw_line)
            continue

        # Multi-line $$ display math block toggle
        stripped = content.strip()
        if stripped == "$$":
            in_math_block = not in_math_block
            out_lines.append(raw_line)
            continue
        if in_math_block:
            out_lines.append(raw_line)
            continue

        fixed_content, n = fix_line(content)
        total_fixes += n
        out_lines.append(fixed_content + nl)

    return fm_prefix + "".join(out_lines), total_fixes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check and auto-fix CommonMark `**...**` delimiter boundaries in Markdown files."
    )
    parser.add_argument("files", nargs="+", help="Markdown file path(s)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check and exit non-zero if any file needs fixing (do not write changes)",
    )
    args = parser.parse_args()

    any_unfixed = False
    for f in args.files:
        p = pathlib.Path(f).expanduser().resolve()
        orig = p.read_text(encoding="utf-8")
        fixed, count = fix_markdown_text(orig)
        if count > 0:
            if args.check:
                print(f"[NEEDS FIX] {p}: {count} bold boundary issue(s)")
                any_unfixed = True
            else:
                p.write_text(fixed, encoding="utf-8")
                print(f"[FIXED] {p}: {count} bold boundary issue(s) repaired")
        else:
            print(f"[OK] {p}: 0 issues")

    if args.check and any_unfixed:
        sys.exit(1)


if __name__ == "__main__":
    main()
