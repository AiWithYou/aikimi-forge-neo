import re
from os.path import commonprefix
from typing import TYPE_CHECKING

from modules import scripts, shared

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing


_block_comment = re.compile(r"/\*.*?\*/", re.DOTALL)
# Start only at the beginning of a whitespace run, not at every space within it.
_line_comment = re.compile(r"(?:^|(?<=\S))[^\S\n]*(?:#|//).*", re.MULTILINE)


def _block_region(text: str):
    """Avoid retrying each unmatched opener after the last possible closing delimiter."""
    head, closer, tail = text.rpartition("*/")
    return head + closer, tail


def strip_comments(text: str) -> str:
    if not shared.opts.enable_prompt_comments:
        return text

    body, tail = _block_region(text)
    return _line_comment.sub("", _block_comment.sub("", body) + tail)


def _prompt_lines(raw: str):
    """Split only at newlines outside block comments."""
    start = 0
    body, tail = _block_region(raw)
    for match in re.finditer(_block_comment.pattern + r"|\n", body, re.DOTALL):
        if match[0] == "\n":
            yield raw[start:match.start()]
            start = match.end()
    first, *rest = tail.split("\n")
    yield body[start:] + first
    yield from rest


def _update_line(raw: str, line: str) -> str:
    original = strip_comments(raw)
    if original == raw:
        return line
    if original == line:
        return raw

    # Extend the changed range to whole tags, even when their multipliers share a suffix.
    start = len(commonprefix((original, line)))
    end = len(line) - len(commonprefix((original[start:][::-1], line[start:][::-1])))
    for tag in re.finditer(r"<[^<>]*>", line):
        if tag.start() < start < tag.end():
            start = tag.start()
        if tag.start() < end < tag.end():
            end = tag.end()

    # Keep leading blocks before the edit even when the intervening spaces were removed.
    leading = len(original) - len(original[start:].lstrip())
    parts = []
    cursor = skipped = 0
    body, _ = _block_region(raw)
    for block in _block_comment.finditer(body):
        pos = block.start() - skipped
        if pos >= len(original):
            break
        target = min(pos, start) if pos <= leading else max(end, pos + len(line) - len(original))
        parts.extend((line[cursor:target], block[0]))
        cursor = target
        skipped += len(block[0])

    # The rest of the raw line includes trailing blocks, whitespace and any line comment.
    updated = "".join(parts) + line[cursor:] + raw[len(original) + skipped:]
    # A line comment can consume intentional trailing whitespace. Only discard that line's comments.
    return updated if strip_comments(updated) == line else line


def update_prompt_with_comments(raw: str, prompt: str, *, before_default: str | None = None) -> str:
    """Keep comments on the corresponding lines, including when a final newline is removed."""
    sources = list(_prompt_lines(raw))
    # Match the rows before an appended default changes the identity of the final tag line.
    lines = (prompt if before_default is None else before_default).split("\n")
    if len(sources) > 1 or len(lines) > 1:
        # A LoRA-only row can be inserted, moved or deleted without changing the text rows.
        def text(line):
            return re.sub(r"<lora:[^<>]+>", "", line).strip()

        before = [text(strip_comments(row)) for row in sources]
        after = [text(line) for line in lines]
        if before != after and [s for s in before if s] == [s for s in after if s]:
            # Match repeated rows in order, and tag-only rows by their exact tags.
            by_line = {}
            for row, key in zip(reversed(sources), reversed(before), strict=True):
                by_line.setdefault(key or strip_comments(row).strip(), []).append(row)
            sources = []
            for line, key in zip(lines, after, strict=True):
                matches = by_line.get(key or line.strip())
                sources.append(matches.pop() if matches else "")

    rows = iter(sources)
    updated = "\n".join(_update_line(next(rows, ""), line) for line in prompt.split("\n"))
    return updated if strip_comments(updated) == prompt else prompt


class ScriptComments(scripts.Script):
    def title(self):
        return "Comments"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def process(self, p: "StableDiffusionProcessing", *args):
        if not shared.opts.enable_prompt_comments:
            return

        if shared.opts.save_prompt_comments:
            p._all_prompts_c = p.all_prompts.copy()
            p._all_negative_prompts_c = p.all_negative_prompts.copy()

        p.all_prompts = [strip_comments(x) for x in p.all_prompts]
        p.all_negative_prompts = [strip_comments(x) for x in p.all_negative_prompts]

        p.main_prompt = strip_comments(p.main_prompt)
        p.main_negative_prompt = strip_comments(p.main_negative_prompt)

        if getattr(p, "enable_hr", False):
            p.all_hr_prompts = [strip_comments(x) for x in p.all_hr_prompts]
            p.all_hr_negative_prompts = [strip_comments(x) for x in p.all_hr_negative_prompts]

            p.hr_prompt = strip_comments(p.hr_prompt)
            p.hr_negative_prompt = strip_comments(p.hr_negative_prompt)


shared.options_templates.update(
    shared.options_section(
        ("ui_comments", "Comments", "ui"),
        {
            "enable_prompt_comments": shared.OptionInfo(True, "Remove Comments from Prompts").html(
                """
<b>Comment Syntax:</b><br>
<ul style='margin-left: 2em'>
<li># ...</li>
<li>// ...</li>
<li>/* ... */</li>
</ul>
                """
            ),
            "save_prompt_comments": shared.OptionInfo(False, "Save Raw Comments").info("include the comments in Infotext"),
        },
    )
)
