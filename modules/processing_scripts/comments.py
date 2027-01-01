import re
from os.path import commonprefix
from typing import TYPE_CHECKING

from modules import scripts, shared

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing


_block_comment = re.compile(r"/\*.*?\*/", re.DOTALL)
_line_comment = re.compile(r"[^\S\n]*(?:#|//).*")


def strip_comments(text: str) -> str:
    if not shared.opts.enable_prompt_comments:
        return text

    return _line_comment.sub("", _block_comment.sub("", text))


def _prompt_lines(raw: str):
    """Split only at newlines outside block comments."""
    start = 0
    for match in re.finditer(_block_comment.pattern + r"|\n", raw, re.DOTALL):
        if match[0] == "\n":
            yield raw[start:match.start()]
            start = match.end()
    yield raw[start:]


def update_prompt_with_comments(raw: str, prompt: str) -> str:
    """Apply only the changed text, leaving surrounding comments in place."""
    without_blocks = _block_comment.sub("", raw)
    original = _line_comment.sub("", without_blocks)
    if original == raw:
        return prompt
    if prompt == original:
        return raw

    # Find the edit in the active prompt, excluding the unchanged prefix and suffix.
    start = end = len(original)
    if prompt.startswith(original):
        replacement = prompt[start:]
    elif "\n" in original and original.count("\n") == prompt.count("\n"):
        # A tag edit and a default appended on a later line must not erase intervening comments.
        lines = zip(_prompt_lines(raw), prompt.split("\n"), strict=True)
        updated = "\n".join(update_prompt_with_comments(line, edited) for line, edited in lines)
        return updated if strip_comments(updated) == prompt else prompt
    else:
        start = len(commonprefix((original, prompt)))
        suffix = len(commonprefix((original[start:][::-1], prompt[start:][::-1])))
        end -= suffix
        replacement = prompt[start:len(prompt) - suffix]

    # Map back through the two comment removals in reverse order.
    for pattern, text in ((_line_comment, without_blocks), (_block_comment, raw)):
        for match in pattern.finditer(text):
            if match.start() >= end:
                break
            if match.start() <= start:
                start += len(match[0])
            end += len(match[0])

    # Replacing even a space between two blocks can put the first block inside the edit.
    blocks = "".join(_block_comment.findall(raw, start, end))
    updated = raw[:start] + replacement + blocks + raw[end:]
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
