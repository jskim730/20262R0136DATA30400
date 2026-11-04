"""Conservative, local-only cleaning. Never log or report source text."""

from collections import Counter
from dataclasses import dataclass
from html import unescape
from html.entities import html5
import json
from pathlib import Path
import re

from .encoder_data import file_sha256, validate_rows
from .paths import PROJECT_ROOT


DATASETS = ("catalog", "train_gold", "test_queries")
PRODUCT_FIELDS = ("title", "store", "features", "description")
ENTITY = re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")
# Complete tags with syntactically plausible attributes only. Unknown tags,
# comparisons such as '< 5', and unclosed/malformed markup remain literal text.
TAG = re.compile(
    r'''</?(?P<tag>[A-Za-z][A-Za-z0-9]*)(?=[\s/>])'''
    r'''(?:\s+[A-Za-z_:][A-Za-z0-9_.:-]*(?:\s*=\s*'''
    r'''(?:"[^"<>]*"|'[^'<>]*'|[^\s"'`=<>]+))?)*\s*/?>'''
)
ASCII_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")


@dataclass(frozen=True)
class CleaningConfig:
    decode_entities: bool
    block_tags: list
    inline_tags: list
    replace_zero_width_space: bool
    strip_leading_bom: bool
    replace_ascii_controls: bool
    normalize_whitespace: bool

    def __post_init__(self):
        for key in ("decode_entities", "replace_zero_width_space", "strip_leading_bom",
                    "replace_ascii_controls", "normalize_whitespace"):
            if type(getattr(self, key)) is not bool:
                raise ValueError("Cleaning switches must be boolean")
        allowed_block = {"br", "p", "div", "ul", "ol", "li"}
        allowed_inline = {"b", "strong", "i", "em", "span"}
        for tags, allowed in ((self.block_tags, allowed_block), (self.inline_tags, allowed_inline)):
            if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
                raise ValueError("Tag lists must contain strings")
            if len(set(tags)) != len(tags) or set(tags) - allowed:
                raise ValueError("Choose unique supported formatting tags")


class TextCleaner:
    def __init__(self, config):
        self.config = config
        self.block_tags = set(config.block_tags)
        self.inline_tags = set(config.inline_tags)

    def clean(self, text):
        events = Counter()
        if self.config.decode_entities and "&" in text:
            def decode(match):
                reference = match.group()
                name = reference[1:-1]
                if not name.startswith("#") and name + ";" not in html5:
                    return reference
                if name.startswith("#"):
                    value = int(name[2:], 16) if name[1:2].lower() == "x" else int(name[1:])
                    # Do not silently delete/replace invalid numeric references.
                    if value == 0 or value > 0x10ffff or 0xd800 <= value <= 0xdfff:
                        return reference
                decoded = unescape(reference)
                if not decoded or "\ufffd" in decoded:
                    return reference
                if decoded != reference:
                    events["entity_references_decoded"] += 1
                return decoded

            # Fully unwrap nested, valid encodings so rerunning cannot decode
            # another layer. Each successful replacement shortens the string.
            while True:
                decoded = ENTITY.sub(decode, text)
                if decoded == text:
                    break
                text = decoded

        def strip_tag(match):
            tag = match["tag"].lower()
            if tag not in self.block_tags | self.inline_tags:
                return match.group()
            events["html_tags_removed"] += 1
            if tag in self.block_tags:
                events["block_boundaries_inserted"] += 1
                return "\n"
            # Inline markup does not introduce a word boundary in HTML:
            # water<b>proof</b> must remain waterproof.
            return ""

        if "<" in text:
            text = TAG.sub(strip_tag, text)
        if self.config.strip_leading_bom:
            trimmed = text.lstrip("\ufeff")
            events["leading_bom_removed"] += len(text) - len(trimmed)
            text = trimmed
        if self.config.replace_zero_width_space:
            events["zero_width_spaces_replaced"] += text.count("\u200b")
            text = text.replace("\u200b", " ")
        if self.config.replace_ascii_controls:
            text, count = ASCII_CONTROL.subn(" ", text)
            events["ascii_controls_replaced"] += count
        if self.config.normalize_whitespace:
            before = text
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            text = HORIZONTAL_SPACE.sub(" ", text)
            text = re.sub(r" *\n *", "\n", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            events["whitespace_normalized_texts"] += text != before
        return text, events


def clean_rows(rows, name, cleaner):
    """Keep every record, key, ID, label, metadata value and review order."""
    cleaned = []
    fields = {}
    changed_rows = changed_reviews = 0

    def apply(text, field):
        stats = fields.setdefault(field, Counter())
        result, events = cleaner.clean(text)
        stats.update(events)
        stats["texts"] += 1
        stats["changed_texts"] += result != text
        stats["characters_before"] += len(text)
        stats["characters_after"] += len(result)
        stats["nonempty_to_empty"] += bool(text.strip()) and not result.strip()
        # Check the actual generated text, not just a synthetic sample.
        if cleaner.clean(result)[0] != result:
            raise ValueError("Cleaning is not idempotent; inspect policy locally")
        return result

    for row in rows:
        result = dict(row)
        if name == "catalog":
            for field in PRODUCT_FIELDS:
                result[field] = apply(row[field], field)
        else:
            result["reviews"] = []
            for review in row["reviews"]:
                new_review = dict(review)
                new_review["text"] = apply(review["text"], "review_text")
                changed_reviews += new_review["text"] != review["text"]
                result["reviews"].append(new_review)
        changed_rows += result != row
        cleaned.append(result)
    validate_rows(cleaned, name)
    return cleaned, {"rows": len(rows), "changed_rows": changed_rows,
                     "changed_reviews": changed_reviews, "fields": fields}


def validate_preservation(original, cleaned, name):
    if len(original) != len(cleaned):
        raise ValueError("Cleaning changed row count")
    for before, after in zip(original, cleaned):
        if before.keys() != after.keys():
            raise ValueError("Cleaning changed row schema")
        if name == "catalog":
            unchanged_keys = before.keys() - set(PRODUCT_FIELDS)
        else:
            unchanged_keys = before.keys() - {"reviews"}
            if len(before["reviews"]) != len(after["reviews"]):
                raise ValueError("Cleaning changed review count")
            for old_review, new_review in zip(before["reviews"], after["reviews"]):
                if old_review.keys() != new_review.keys() or any(
                        old_review[k] != new_review[k] for k in old_review if k != "text"):
                    raise ValueError("Cleaning changed review metadata")
        if any(before[k] != after[k] for k in unchanged_keys):
            raise ValueError("Cleaning changed IDs, labels or metadata")


def verify_originals():
    manifest_path = PROJECT_ROOT / "data/source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    for entry in manifest["files"]:
        path = (PROJECT_ROOT / entry["path"]).resolve()
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Supplied original failed manifest verification")
    return len(manifest["files"])


def resolve(path):
    path = Path(path)
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def write_json(path, value):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

