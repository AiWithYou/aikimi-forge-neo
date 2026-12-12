import hashlib
import lzma
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

_CLIP = Path(__file__).parent / "clip"
_ANIMA = Path(__file__).parent / "circlestone-labs/Anima/tokenizer/tokenizer.json.xz"
_ANIMA_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def load_tokenizer(cls, directory):
    """Load local model-specific settings with a temporary copy of the vocabulary."""
    directory = Path(directory)
    # SDXL's five CLIP tokenizers share the vocabulary, but not their special tokens.
    source = _CLIP if cls.__name__ == "CLIPTokenizer" else directory
    tokenizer = source / "tokenizer.json.xz"
    if tokenizer.is_file():
        archives = (tokenizer,)
    elif cls.__name__ == "AutoTokenizer" and (directory / "tokenizer.json").is_file():
        # The Anima extension also accepts a user-supplied Qwen3.5 tokenizer.
        return cls.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    else:
        archives = (source / "vocab.json.xz", source / "merges.txt.xz")

    with TemporaryDirectory(prefix="forge-tokenizer-") as folder:
        target = Path(folder)
        for name in ("tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
            if (directory / name).is_file():
                shutil.copyfile(directory / name, target / name)
        for archive in archives:
            path = target / archive.stem
            with lzma.open(archive) as compressed, path.open("wb") as output:
                shutil.copyfileobj(compressed, output)
            if archive.absolute() == _ANIMA:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != _ANIMA_SHA256:
                        raise ValueError("Invalid Anima tokenizer")
        return cls.from_pretrained(target, local_files_only=True, trust_remote_code=False)
