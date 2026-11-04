"""Canonical preprocessing directly from raw, without stage datasets.

Keep transformation implementations shared with historical entry points.
The frozen output hashes verify data equivalence, independent of run metadata.
"""

import argparse
from collections import Counter
from datetime import datetime,timezone
import importlib.metadata
from pathlib import Path
import shutil
import unicodedata

from .catalog_cleaning import CatalogCleaner
from .encoder_data import file_sha256,load_raw_source,validate_rows
from .data_contract import policy_fingerprint
from .paths import PROJECT_ROOT
from .preprocessing import CleaningConfig,TextCleaner,clean_rows,validate_preservation,verify_originals,write_json
from .tokenizer_cleaning import UnkCleaner
from .tokenizer_utils import FIELDS,load_tokenizer,process_texts,read_json,resolve


DATASETS = ("catalog","train_gold","test_queries")


def runtime_versions():
    return {"unicode_version":unicodedata.unidata_version,
            "packages":{name:importlib.metadata.version(name) for name in ("regex","tokenizers","transformers")}}


class Preprocessor:
    def __init__(self, config, tokenizer):
        self.config = config
        if config["schema_version"] != 1 or config["policy_name"] != "review_matching_clean":
            raise ValueError("Unsupported integrated policy")
        self.basic = TextCleaner(CleaningConfig(**config["basic_cleaning"]))
        self.catalog_stage = CatalogCleaner(config["catalog_cleaning"])
        self.normalized = UnkCleaner(tokenizer,config["tokenizer_cleaning"])

    def apply(self, original, name):
        if name not in DATASETS:
            raise ValueError("Unsupported dataset")
        basic,basic_stats = clean_rows(original,name,self.basic)
        print(f"Stage basic complete: {name}",flush=True)
        catalog_stats = Counter()
        catalog_audit = []
        if name == "catalog":
            catalog_stage = []
            for row in basic:
                result,events,trace,_ = self.catalog_stage.clean(row)
                if result != row:
                    if self.catalog_stage.clean(result)[0] != result:
                        raise ValueError("Catalog stage not idempotent")
                    catalog_audit.append({"item_id":row["item_id"],"trace":trace,"events":events})
                catalog_stats.update(events)
                catalog_stats["changed_rows"] += result != row
                catalog_stage.append(result)
        else:
            catalog_stage = basic
        validate_rows(catalog_stage,name)
        validate_preservation(original,catalog_stage,name)
        print(f"Stage catalog_stage complete: {name}",flush=True)
        final = [dict(row) for row in catalog_stage]
        normalization_stats,normalization_audit = {},[]
        if name == "catalog":
            for field in FIELDS:
                values,stats,traces = process_texts([row[field] for row in catalog_stage],self.normalized,self.config["tokenizer_cleaning"])
                normalization_stats[field] = stats
                for i,value in enumerate(values):
                    final[i][field] = value
                for trace in traces:
                    index = trace.pop("text_index")
                    trace.update(item_id=catalog_stage[index]["item_id"],field=field)
                    normalization_audit.append(trace)
                print(f"Stage normalized field complete: {name}/{field}",flush=True)
        else:
            values,stats,traces = process_texts([r["text"] for row in catalog_stage for r in row["reviews"]],self.normalized,self.config["tokenizer_cleaning"])
            normalization_stats["review_text"] = stats
            for i,row in enumerate(catalog_stage):
                final[i]["reviews"] = [dict(r,text=values[5*i+j]) for j,r in enumerate(row["reviews"])]
            for trace in traces:
                index = trace.pop("text_index")
                trace.update(query_id=catalog_stage[index//5]["query_id"],review_index=index%5,field="review_text")
                normalization_audit.append(trace)
        validate_rows(final,name)
        validate_preservation(original,final,name)
        changed_texts,characters_before,characters_after = 0,0,0
        for a,b in zip(original,final):
            pairs = [(a[f],b[f]) for f in FIELDS] if name == "catalog" else [
                (x["text"],y["text"]) for x,y in zip(a["reviews"],b["reviews"])]
            for before,after in pairs:
                changed_texts += before != after
                characters_before += len(before)
                characters_after += len(after)
        stats = {"rows":len(original),"changed_rows_raw_to_final":sum(a != b for a,b in zip(original,final)),
                 "changed_texts_raw_to_final":changed_texts,"characters_before":characters_before,
                 "characters_after":characters_after,"basic":basic_stats,"catalog_stage":catalog_stats,"normalized":normalization_stats}
        return final,stats,{"catalog_stage":catalog_audit,"normalized":normalization_audit}


def run(config_path, output_dir=None, report_stem=None, download_tokenizer=False):
    config_path = resolve(config_path)
    config = read_json(config_path)
    config = dict(config)
    if output_dir is not None: config["output_dir"] = output_dir
    if report_stem is not None: config["report_stem"] = report_stem
    output,stem = resolve(config["output_dir"]),resolve(config["report_stem"])
    report_paths = [Path(str(stem)+suffix) for suffix in (".json",".md")]
    if (not output.is_relative_to(PROJECT_ROOT / "data") or output.is_relative_to(PROJECT_ROOT / "data/raw")
            or not stem.is_relative_to(PROJECT_ROOT / "reports")):
        raise ValueError("Output/report paths must stay under project output directories")
    if (output / "manifest.json").exists():
        from .processed_data import ProcessedSource
        source = ProcessedSource(output,file_sha256(output / "manifest.json"))
        if source.manifest.get("policy_sha256") != policy_fingerprint(config):
            raise ValueError("Existing processed rules differ; choose a new output directory")
        for name in DATASETS:
            rows,digest = source(name)
            if digest != config["expected_output_sha256"][name+".json"]:
                raise ValueError("Existing processed data differs from frozen hashes")
            del rows
        print("Verified existing canonical processed dataset",flush=True)
        return read_json(output / "summary.json")
    if any((output / (name+".json")).exists() for name in DATASETS) or any(p.exists() for p in report_paths):
        raise FileExistsError("Partial output/report exists; choose fresh paths")
    if file_sha256(PROJECT_ROOT / "data/source_manifest.json") != config["raw_manifest_sha256"]:
        raise ValueError("Raw manifest hash mismatch")
    if set(config["expected_output_sha256"]) != {name+".json" for name in DATASETS}:
        raise ValueError("Frozen output hashes must name the three dataset files")
    versions = runtime_versions()
    if versions != config["expected_runtime"]:
        raise ValueError("Runtime differs from frozen processed data; use the recorded dependency/Unicode versions")
    original_count = verify_originals()
    processor = Preprocessor(config,load_tokenizer(config["tokenizer_cleaning"],download=download_tokenizer))
    output.mkdir(parents=True,exist_ok=True)
    stem.parent.mkdir(parents=True,exist_ok=True)
    write_json(output / "config.json",config)
    summary = {"status":"running","created_at_utc":datetime.now(timezone.utc).isoformat(),
               "policy_name":config["policy_name"],"config":config,"runtime":versions,
               "output_dir":output.relative_to(PROJECT_ROOT).as_posix(),"datasets":{}}
    write_json(output / "summary.json",summary)
    manifest = {"schema_version":1,"policy_name":config["policy_name"],"policy_sha256":policy_fingerprint(config),
                "source_manifest_sha256":config["raw_manifest_sha256"],"files":[]}
    for name in DATASETS:
        raw,digest = load_raw_source(name)
        final,stats,audit = processor.apply(raw,name)
        target = output / (name+".json")
        write_json(target,final)
        reloaded = read_json(target)
        if reloaded != final:
            raise ValueError("Output JSON roundtrip mismatch")
        validate_preservation(raw,reloaded,name)
        result_hash = file_sha256(target)
        expected = config["expected_output_sha256"][target.name]
        if result_hash != expected:
            raise ValueError("Integrated output differs from frozen processed data: " + name)
        stats.update(output_sha256=result_hash,reference_sha256=expected,matches_frozen_processed_hash=True)
        summary["datasets"][name] = stats
        manifest["files"].append({"path":target.name,"rows":len(final),"bytes":target.stat().st_size,
                                  "sha256":result_hash,"source_sha256":digest})
        write_json(output / (name+"_audit.json"),audit)
        write_json(output / "summary.json",summary)
        print(f"Verified byte-identical to frozen processed data: {name} ({len(final)} rows)",flush=True)
        del raw,final,reloaded,audit
    write_json(output / "manifest.json",manifest)
    names = ["preprocessing_pipeline.py","preprocessing.py","catalog_cleaning.py","tokenizer_cleaning.py",
             "tokenizer_utils.py","encoder_data.py","paths.py","processed_data.py","data_contract.py"]
    paths = [PROJECT_ROOT / "src/review_matching" / name for name in names]
    paths.append(PROJECT_ROOT / "scripts/preprocess.py")
    hashes = {}
    for path in paths:
        name = path.relative_to(PROJECT_ROOT).as_posix()
        target = output / "code" / name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        hashes[name] = file_sha256(path)
    summary.update(status="complete",code_sha256=hashes,
                   validation={"original_files_verified_before":original_count,"original_files_verified_after":verify_originals(),
                               "no_intermediate_dataset_files_read":True,"frozen_processed_hashes_identical":True,
                               "metadata_ids_order_labels_preserved":True,"json_roundtrip":True,
                               "retrieval_training_external_api":False})
    write_json(output / "summary.json",summary)
    write_json(report_paths[0],summary)
    write_report(report_paths[1],summary)
    return summary


def write_report(path,summary):
    lines = ["# 확정 전처리 데이터 생성 기록", "",
             "원본 검증 → 기본 cleaning → catalog 중복/장식 정리 → tokenizer-aware 정규화를 단일 코드로 실행했다.",
             "중간 버전 데이터는 필요하지 않으며, 확정한 데이터의 기대 SHA-256과 세 JSON의 바이트 일치를 검증한다.", "",
             f"- 출력: `{summary['output_dir']}`", "",
             "| 대상 | 행 수 | Raw 대비 변경 행 | 기대 해시 일치 |", "|---|---:|---:|---|"]
    for name,s in summary["datasets"].items():
        lines.append(f"| {name} | {s['rows']:,} | {s['changed_rows_raw_to_final']:,} | 확인 |")
    lines += ["", "```powershell", r"& .\.venv\Scripts\python.exe scripts/preprocess.py", "```", "",
              "원본은 data/raw/, 결과는 data/processed/이며 일반 검색/인코딩/학습은 전처리 데이터를 기본으로 읽는다.",
              "최초 tokenizer 파일 준비에는 --download-tokenizer를 사용한다. 고정 revision과 파일 해시를 검증하며 리뷰는 외부로 보내지 않는다.",
              "기존의 올바른 출력은 검증 후 재사용한다. 독립 재현은 --output-dir data/reproduction --report-stem reports/preprocessing_reproduction으로 실행한다.",
              "임베딩·검색·학습·튜닝은 수행하지 않았다. 기존 raw 벡터/캐시는 확정 입력과 호환되지 않으므로 다시 만들어야 한다.", ""]
    path.write_text("\n".join(lines),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/preprocessing.json")
    parser.add_argument("--output-dir")
    parser.add_argument("--report-stem")
    parser.add_argument("--download-tokenizer",action="store_true")
    args = parser.parse_args()
    run(args.config,args.output_dir,args.report_stem,args.download_tokenizer)


if __name__ == "__main__":
    main()
