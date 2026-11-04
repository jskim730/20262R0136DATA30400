"""Deterministic UNK-targeted rules; preserve unknown words and emoji meaning.

No blanket UNK deletion or global Unicode normalization. Edits are restricted
to original UNK offsets, with grapheme-safe handling of selectors/ZWJ emoji.
"""

from collections import Counter
import hashlib
import re
import unicodedata

import regex


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def unknown_stats(text, ids, offsets, unk_id):
    intervals = [(a,b) for token,(a,b) in zip(ids,offsets) if token == unk_id]
    return {"tokens":len(ids), "unk_tokens":len(intervals), "texts_with_unk":int(bool(intervals)),
            "alphanumeric_characters_under_unk":sum(
                sum(c.isalnum() for c in text[a:b]) for a,b in intervals),
            "ascii_only_unk_spans":sum(text[a:b].isascii() for a,b in intervals),
            "over_100_character_unk_spans":sum(b-a > 100 for a,b in intervals)}


class UnkCleaner:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        self.units = {chr(int(key,16)):value for key,value in config["unit_replacements"].items()}
        self.punctuation = {chr(int(key,16)):value for key,value in config["punctuation_replacements"].items()}
        self.fractions = {chr(int(key,16)) for key in config["fraction_codepoints"]}
        self.decorative = {chr(int(key,16)) for key in config["decorative_heading_codepoints"]}
        self.categories = set(config["isolate_unknown_symbol_categories"])
        if self.categories - {"So","Sm","Sk"}:
            raise ValueError("Unknown letters/numbers must never be treated as discardable symbols")
        if self.decorative - set("✅✔✓☑✨"):
            raise ValueError("Unreviewed decorative heading symbol")
        self.support_cache = {}
        for value in self.units.values():
            if not value or tokenizer.unk_token_id in tokenizer.encode(value,add_special_tokens=False):
                raise ValueError("Unit replacement must be fully supported by the pinned tokenizer")

    def unsupported(self, text):
        if text not in self.support_cache:
            self.support_cache[text] = self.tokenizer.unk_token_id in self.tokenizer.encode(text,add_special_tokens=False)
        return self.support_cache[text]

    def heading_text(self, text):
        # Test the same context before/after bracket/font normalization, and
        # skip a chain of decorative markers together. Otherwise e.g. a tick
        # before U+3016 would become removable only on the second run.
        text = text.lstrip(" \t")
        while text:
            match = regex.match(r"\X",text)
            cluster = match.group()
            canonical = self.punctuation.get(cluster,cluster)
            if len(cluster) == 1 and any(lo <= ord(cluster) <= hi for lo,hi in self.config["ascii_compatibility_ranges"]):
                canonical = unicodedata.normalize("NFKC",cluster)
            if canonical in ("[","(","【","（") or cluster.rstrip("\ufe0e\ufe0f") in self.decorative:
                text = text[len(cluster):].lstrip(" \t")
            else:
                break
        return text

    def clean(self, text, ids=None, offsets=None):
        if ids is None:
            encoded = self.tokenizer(text,add_special_tokens=False,truncation=False,
                                     return_offsets_mapping=True,return_attention_mask=False,verbose=False)
            ids,offsets = encoded["input_ids"],encoded["offset_mapping"]
        bad = [(a,b) for token,(a,b) in zip(ids,offsets) if token == self.tokenizer.unk_token_id]
        if not bad:
            return text,[]
        edits, cursor = [],0
        for match in regex.finditer(r"\X",text):
            a,b = match.span()
            while cursor < len(bad) and bad[cursor][1] <= a:
                cursor += 1
            if cursor >= len(bad):
                break
            if bad[cursor][0] >= b:
                continue
            cluster = match.group()
            replacement = reason = None
            # Exact unit identities in the config, surrounded by word boundaries.
            if cluster in self.units:
                replacement,reason = " " + self.units[cluster] + " ","unit_notation"
            elif cluster in self.punctuation:
                replacement,reason = self.punctuation[cluster],"punctuation_notation"
            elif cluster in self.fractions:
                replacement = " " + unicodedata.normalize("NFKC",cluster).replace("⁄","/") + " "
                reason = "fraction_notation"
            elif len(cluster) == 1 and any(lo <= ord(cluster) <= hi for lo,hi in self.config["ascii_compatibility_ranges"]):
                compatible = unicodedata.normalize("NFKC",cluster)
                # Only reviewed compatibility blocks and printable ASCII targets;
                # do not apply NFKC globally (e.g. to micro signs/other scripts).
                if compatible != cluster and compatible.isascii() and compatible.isprintable():
                    replacement,reason = compatible,"ascii_compatibility"
            elif self.unsupported(cluster):
                base = cluster.rstrip("\ufe0e\ufe0f")
                heading = self.heading_text(text[b:])
                if base in self.decorative and heading and heading[0].isalpha():
                    replacement,reason = " ","decorative_heading"
                elif (any(unicodedata.category(c) in self.categories for c in cluster)
                      and (not self.config["isolate_only_if_unk_contains_alphanumeric"]
                           or any(c.isalnum() for c in text[bad[cursor][0]:bad[cursor][1]]))
                      and ((a > 0 and not text[a-1].isspace())
                           or (b < len(text) and not text[b].isspace()))):
                    # Ambiguous icons (food, heart, warning, emotion, etc.) stay.
                    # Isolating them may rescue words swallowed by the same UNK.
                    replacement,reason = " " + cluster + " ","symbol_word_boundary"
            if replacement is not None:
                edits.append({"span_in_parent_text":[a,b],"reason":reason,
                              "source_codepoints":[f"{ord(c):04X}" for c in cluster],
                              "removed_sha256":text_sha256(cluster),
                              "replacement_codepoints":[f"{ord(c):04X}" for c in replacement]})
        if not edits:
            return text,[]
        if self.config["coalesce_adjacent_symbol_edits"]:
            # Adjacent emoji form one preserved run, rather than one new UNK
            # per grapheme. This rescues surrounding words without inflating
            # a symbol-only sequence into multiple artificial token boundaries.
            coalesced = []
            for edit in edits:
                if (coalesced and edit["reason"] == "symbol_word_boundary"
                        and coalesced[-1]["reason"] == "symbol_word_boundary"
                        and coalesced[-1]["span_in_parent_text"][1] == edit["span_in_parent_text"][0]):
                    previous = coalesced[-1]
                    start,end = previous["span_in_parent_text"][0],edit["span_in_parent_text"][1]
                    fragment = text[start:end]
                    previous.update(span_in_parent_text=[start,end],
                                    source_codepoints=[f"{ord(c):04X}" for c in fragment],
                                    removed_sha256=text_sha256(fragment),
                                    replacement_codepoints=[f"{ord(c):04X}" for c in " "+fragment+" "])
                else:
                    coalesced.append(edit)
            edits = coalesced
        chunks, cursor = [],0
        for edit in edits:
            a,b = edit["span_in_parent_text"]
            chunks += [text[cursor:a],"".join(chr(int(c,16)) for c in edit["replacement_codepoints"])]
            cursor = b
        chunks.append(text[cursor:])
        result = re.sub(r"[^\S\n]+"," ","".join(chunks))
        result = re.sub(r" *\n *","\n",result).strip()
        if not result or result == text:
            return text,[]
        return result,edits


def event_counts(edits):
    return Counter(edit["reason"] for edit in edits)
