"""Pinned local tokenizer and text-free UNK diagnostics."""

from collections import Counter
import json
from pathlib import Path
import unicodedata

from .encoder_data import file_sha256
from .paths import PROJECT_ROOT
from .tokenizer_cleaning import event_counts,text_sha256,unknown_stats

FIELDS = ("title","store","features","description")

def resolve(path):
    return (PROJECT_ROOT / Path(path)).resolve()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def prepare_tokenizer(config, download=False):
    folder = resolve(config["tokenizer_dir"])
    for name,entry in config["tokenizer_files"].items():
        path = folder / name
        if not path.is_file():
            if not download:
                raise FileNotFoundError("Pinned tokenizer missing; run scripts/preprocess.py --download-tokenizer")
            from urllib.request import urlopen
            folder.mkdir(parents=True,exist_ok=True)
            url = f"https://huggingface.co/{config['model_id']}/resolve/{config['revision']}/{name}"
            with urlopen(url,timeout=30) as response:
                content = response.read()
            import hashlib
            if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                raise ValueError("Downloaded tokenizer hash mismatch")
            path.write_bytes(content)
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Pinned tokenizer hash/size mismatch")
    return folder

def load_tokenizer(config, download=False):
    from transformers import AutoTokenizer
    folder = prepare_tokenizer(config,download)
    tokenizer = AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    if not tokenizer.is_fast or tokenizer.unk_token_id is None:
        raise ValueError("A fast tokenizer with offsets and UNK is required")
    return tokenizer


def process_texts(texts, cleaner, config):
    tokenizer = cleaner.tokenizer
    n = config["batch_size"]
    if type(n) is not int or n < 1:
        raise ValueError("Batch size must be positive")
    results, audit = [],[]
    counts,before_stats,after_stats,changes = Counter(),Counter(),Counter(),Counter()
    residual = Counter()
    def encode(batch):
        return tokenizer(batch,add_special_tokens=False,truncation=False,padding=False,
                         return_offsets_mapping=True,return_attention_mask=False,verbose=False)
    for start in range(0,len(texts),n):
        batch = texts[start:start+n]
        original = encode(batch)
        cleaned,edits = [],[]
        for text,ids,offsets in zip(batch,original["input_ids"],original["offset_mapping"]):
            result,trace = cleaner.clean(text,ids,offsets)
            cleaned.append(result); edits.append(trace)
        # Reuse unchanged encodings; process only changed strings a second time.
        changed = [i for i,(a,b) in enumerate(zip(batch,cleaned)) if a != b]
        new = encode([cleaned[i] for i in changed]) if changed else None
        new_by_index = {index:(new["input_ids"][j],new["offset_mapping"][j]) for j,index in enumerate(changed)}
        for i,(text,result,trace,old_ids,old_offsets) in enumerate(zip(batch,cleaned,edits,original["input_ids"],original["offset_mapping"])):
            ids,offsets = new_by_index.get(i,(old_ids,old_offsets))
            old_stats = unknown_stats(text,old_ids,old_offsets,tokenizer.unk_token_id)
            new_stats = unknown_stats(result,ids,offsets,tokenizer.unk_token_id)
            before_stats.update(old_stats); after_stats.update(new_stats)
            counts.update(texts=1,changed_texts=int(text != result),characters_before=len(text),characters_after=len(result))
            if text != result:
                repeated,_ = cleaner.clean(result,ids,offsets)
                if repeated != result:
                    raise ValueError("Rules are not idempotent")
                changes.update(event_counts(trace))
                audit.append({"text_index":start+i,"before_sha256":text_sha256(text),"after_sha256":text_sha256(result),
                              "before":old_stats,"after":new_stats,"edits":trace})
            for token,(a,b) in zip(ids,offsets):
                if token == tokenizer.unk_token_id:
                    residual.update(f"{ord(c):04X}" for c in result[a:b] if ord(c)>127)
            results.append(result)
    return results,{"counts":counts,"before":before_stats,"after":after_stats,"edits_by_rule":changes,
                    "residual_unk_non_ascii_codepoints":[{"codepoint":key,"name":unicodedata.name(chr(int(key,16)),"UNKNOWN"),"occurrences":value}
                                                          for key,value in residual.most_common(40)]},audit

