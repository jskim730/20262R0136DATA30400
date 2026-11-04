"""Exact cross-field deduplication and narrowly defined decorative markers.

No model, generated text, fuzzy matching, external API or retrieval is used.
Optional tokenizer-only counts are local and never truncate the saved dataset.
"""

from collections import Counter
import hashlib
import re




FIELDS = ("title", "store", "features", "description")


def normalized(text):
    # Match only case/punctuation/number-identical text; whitespace may differ.
    return " ".join(text.split())


def digest_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def trimmed_span(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end-1].isspace():
        end -= 1
    return start, end


def paragraphs(text):
    return [trimmed_span(text, m.start(), m.end()) for m in re.finditer(r"[^\n]+", text)
            if m.group().strip()]


class CatalogCleaner:
    def __init__(self, config):
        self.config = config
        for key in ("minimum_duplicate_characters", "minimum_duplicate_words", "minimum_standalone_ornaments"):
            if type(config[key]) is not int or config[key] < 1:
                raise ValueError("Cleaning thresholds must be positive integers")
        # This version supports a deliberately small reviewed allowlist only.
        if set(config["bullet_codepoints"]) - {"2705", "2714", "2713", "2611"}:
            raise ValueError("Unreviewed bullet codepoint")
        if set(config["standalone_ornament_codepoints"]) - {"2728", "1F389", "1F38A"}:
            raise ValueError("Unreviewed ornament codepoint")
        bullets = "".join(chr(int(v,16)) for v in config["bullet_codepoints"])
        ornaments = "".join(chr(int(v,16)) for v in config["standalone_ornament_codepoints"])
        if not bullets or not ornaments:
            raise ValueError("Marker allowlists must be nonempty")
        # Do not remove a tick used as a value ('Waterproof: yes/no tick').
        # A heading marker must precede a letter, possibly inside a heading bracket.
        self.bullets = re.compile(r"(?<!\S)(?P<marks>(?:[" + re.escape(bullets)
                                  + r"][\ufe0e\ufe0f]?[ \t]*)+)(?=(?:[\[【(（][ \t]*)?[^\W\d_])")
        self.ornaments = re.compile(r"(?m)^[ \t]*(?P<marks>(?:[" + re.escape(ornaments)
                                    + r"][\ufe0e\ufe0f]?[ \t]*){" + str(config["minimum_standalone_ornaments"]) + r",})$")
        self.marker_characters = set(bullets + ornaments)
        self.abbreviations = {v.lower() for v in config["abbreviations"]}

    def sentences(self, text, start, end):
        cuts = [start]
        for match in re.finditer(r"[.!?](?:[\"'’”\)\]]*)(?=\s+)", text[start:end]):
            boundary = start + match.end()
            punctuation = start + match.start()
            if text[punctuation] == ".":
                word = re.search(r"[\w.]+\.$", text[start:punctuation+1])
                if word and (word.group().lower() in self.abbreviations
                             or re.fullmatch(r"(?:[A-Za-z]\.)+", word.group())):
                    continue
            following = text[boundary:end].lstrip()
            # Conservative: lowercase continuations are not assumed to start a sentence.
            if not following or not (following[0].isupper() or following[0].isdigit()
                                     or following[0] in '\"\'“‘([【'):
                continue
            cuts.append(boundary)
        cuts.append(end)
        return [trimmed_span(text,a,b) for a,b in zip(cuts,cuts[1:]) if text[a:b].strip()]

    def remove_markers(self, text):
        matches = list(self.bullets.finditer(text))
        removed = []
        for match in matches:
            line_prefix = text[text.rfind("\n",0,match.start())+1:match.start()]
            # Inline markers require at least two eligible headings in the field.
            # A lone mid-sentence symbol stays untouched.
            if not line_prefix.strip() or len(matches) >= 2:
                removed.append((match.start(),match.end(),"checklist_heading"))
        removed += [(m.start(),m.end(),"standalone_ornament_line") for m in self.ornaments.finditer(text)]
        removed.sort()
        events = Counter()
        trace, chunks, cursor = [], [], 0
        for start,end,reason in removed:
            if start < cursor:
                continue
            fragment = text[start:end]
            events["marker_groups_removed"] += 1
            events["marker_codepoints_removed"] += sum(c in self.marker_characters for c in fragment)
            events["variation_selectors_removed"] += sum(c in "\ufe0e\ufe0f" for c in fragment)
            for c in fragment:
                if c in self.marker_characters:
                    events[f"removed_U+{ord(c):04X}"] += 1
            trace.append({"span_in_basic_field":[start,end],"reason":reason,"removed_sha256":digest_text(fragment)})
            chunks += [text[cursor:start], "\n" if reason == "standalone_ornament_line" else ""]
            cursor = end
        if not trace:
            return text,events,trace
        chunks.append(text[cursor:])
        result = re.sub(r"\n{3,}", "\n\n", "".join(chunks)).strip()
        # An emoji-only field cannot be proved uninformative: keep it in full.
        if not result:
            return text,Counter(),[]
        return result,events,trace

    def deduplicate(self, features, description):
        if not features.strip() or not description.strip():
            return description,[]
        if normalized(features) == normalized(description):
            evidence = [{"description_span":[0,len(description)],"feature_span":[0,len(features)],
                         "unit":"whole_field","normalized_sha256":digest_text(normalized(description))}]
            return "",evidence
        feature_units = {}
        for start,end in [(0,len(features))] + paragraphs(features):
            for a,b in [(start,end)] + self.sentences(features,start,end):
                feature_units.setdefault(normalized(features[a:b]),(a,b))

        def eligible(key):
            return (len(key) >= self.config["minimum_duplicate_characters"]
                    and len(key.split()) >= self.config["minimum_duplicate_words"])

        evidence = []
        for start,end in paragraphs(description):
            key = normalized(description[start:end])
            units = [(start,end,"paragraph")] if key in feature_units and eligible(key) else [
                (a,b,"sentence") for a,b in self.sentences(description,start,end)]
            for a,b,kind in units:
                key = normalized(description[a:b])
                if key in feature_units and eligible(key):
                    fa,fb = feature_units[key]
                    # Every removal has an exact, still-retained cross-field witness.
                    if normalized(features[fa:fb]) != key:
                        raise ValueError("Duplicate evidence mismatch")
                    evidence.append({"description_span":[a,b],"feature_span":[fa,fb],
                                     "unit":kind,"normalized_sha256":digest_text(key)})
        if not evidence:
            return description,[]
        chunks, cursor = [],0
        for item in evidence:
            start,end = item["description_span"]
            chunks += [description[cursor:start],"\n"]
            cursor = end
        chunks.append(description[cursor:])
        result = re.sub(r" *\n *", "\n", "".join(chunks))
        result = re.sub(r"\n{3,}", "\n\n", result).strip()
        return result,evidence

    def clean(self, row):
        result, events, marker_trace = dict(row), Counter(), {}
        for field in ("features","description"):
            result[field], field_events, trace = self.remove_markers(row[field])
            events.update(field_events)
            if trace:
                marker_trace[field] = trace
        post_markers = {f:result[f] for f in ("features","description")}
        result["description"], duplicates = self.deduplicate(result["features"],result["description"])
        events["duplicate_units_removed"] += len(duplicates)
        events["duplicate_span_characters_removed"] += sum(b-a for item in duplicates for a,b in [item["description_span"]])
        return result,events,{"markers":marker_trace,"duplicates":duplicates},post_markers

