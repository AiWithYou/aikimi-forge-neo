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


def update_prompt_with_comments(raw: str, prompt: str) -> str:
    """Keep appended tags active even when the final line ends in a comment."""
    without_blocks = _block_comment.sub("", raw)
    original = _line_comment.sub("", without_blocks)
    if prompt == original:
        return raw

    end = len(raw)
    if comment := _line_comment.search(without_blocks, without_blocks.rfind("\n") + 1):
        # Map the start of the line comment back through removed block comments.
        end = comment.start()
        for block in _block_comment.finditer(raw):
            if block.start() > end:
                break
            end += len(block[0])

    if prompt.startswith(original):
        return raw[:end] + prompt[len(original):] + raw[end:]

    # A batch script can replace trailing tags or entire lines. Keep the raw
    # prefix only if the resulting prompt still parses as the new text.
    prefix = len(commonprefix((original, prompt)))
    start = end - (len(original) - prefix)
    updated = raw[:start] + prompt[prefix:] + raw[end:]
    return updated if strip_comments(updated) == prompt else prompt + raw[end:]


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
