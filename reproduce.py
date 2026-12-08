"""Fresh local replication of original and hashtag-removal conditions."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

from fetch_artifacts import CONFIG, ROOT, verify_file


def read_indices(name, column="test_index"):
    with (ROOT / "annotations" / name).open(encoding="utf-8", newline="") as f:
        return {int(row[column]): row for row in csv.DictReader(f)}


def match_assets():
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    data = CONFIG["dataset"]
    test = data["splits"]["test"]
    path = hf_hub_download(data["repo"], test["file"], repo_type="dataset",
                           revision=data["revision"], local_files_only=True)
    verify_file(path, test["sha256"])
    rows = pq.read_table(path).to_pylist()
    if len(rows) != test["rows"]:
        raise ValueError("Test split size differs")

    spec = CONFIG["model"]
    for name, digest in spec["artifacts"].items():
        path = hf_hub_download(spec["repo"], name, revision=spec["revision"], local_files_only=True)
        verify_file(path, digest)
    kw = {"revision": spec["revision"], "local_files_only": True}
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], use_fast=True, **kw)
    model = AutoModelForSequenceClassification.from_pretrained(spec["repo"], **kw).eval()
    checks = [(tokenizer.backend_tokenizer.to_str(), "tokenizer_backend_sha256"),
              (model.config.to_json_string(), "config_serialized_sha256")]
    for serialized, key in checks:
        if hashlib.sha256(serialized.encode()).hexdigest() != spec[key]:
            raise ValueError(f"Runtime {key} differs. Check recorded package versions.")
    param = next(model.parameters())
    if model.config.id2label != {0:"non_irony", 1:"irony"} or param.dtype != torch.float32 or param.device.type != "cpu":
        raise ValueError("Unexpected class mapping, precision, or device")
    return rows, tokenizer, model


def masking_text(text, units, indices):
    for i in reversed(indices):
        u = units[i]
        text = text[:u["start"]] + "<mask>" + text[u["end"]:]
    return text


def random_summary(scores, score, tolerance):
    import numpy as np
    if scores is None:
        return None
    return dict(mean=float(scores.mean()), median=float(np.median(scores)), sd=float(scores.std(ddof=1)),
                p025=float(np.quantile(scores,.025)), p975=float(np.quantile(scores,.975)),
                proportion_ge=float(np.mean(scores >= score-tolerance)))


def collect_case(index, text, explainer, score, include_pairs):
    import numpy as np
    from analyze_level2_phase2_joint_faithfulness import pair_sums, rho, structured_random
    from boundary_sensitivity import prepare_assignment
    from random_attribution_baseline import ranking_comparison
    from validate_word_units import validate

    validation = validate(text, explainer.tokenizer)
    units = validation["units"]
    assignments, approximations, _, errors = prepare_assignment(validation)
    run = explainer.prepare(text).attribute(CONFIG["integration_steps"])
    original = score(text, 0)
    if abs(original[1]-run["original_logit"]) > 1e-6:
        raise ValueError("Original logit failed the endpoint consistency check")
    if run["input_ids"] != [t["token_id"] for t in validation["token_mapping"]]:
        raise ValueError("LIG token IDs differ from unit mapping")
    strict = CONFIG["strict_residual"]
    result = dict(test_index=index, units=units, lig=run, logits=original, mapping_errors=errors,
                  boundary_approximation=bool(approximations),
                  strict_residual_pass=run["absolute_delta"] <= strict["absolute_max"]
                  and run["relative_delta"] <= strict["relative_max"])
    if errors:
        result.update(F1=None, F2=None, D=None, reason="mapping_invalid")
        return result
    attributions = [sum(run["token_attributions"][k] for k in ids) for ids in assignments]
    singles = [score(masking_text(text, units, (i,)), 1)[1] for i in range(len(units))]
    effects = [original[1]-v for v in singles]
    f1, r1, reason = ranking_comparison(attributions,effects,index)
    result.update(word_attributions=attributions, single_logits=singles, single_effects=effects,
                  F1=f1, F2=None, D=None, F1_reason=reason, random1=random_summary(r1,f1,1e-12))
    if not include_pairs:
        return result
    pairs = list(itertools.combinations(range(len(units)),2))
    if len(pairs)<2:
        result["F2_reason"] = "insufficient_pairs"
        return result
    joint = [score(masking_text(text,units,pair),2)[1] for pair in pairs]
    deltas = [original[1]-v for v in joint]
    sums = pair_sums(attributions,np.asarray(pairs)).tolist()
    f2, reason2 = rho(sums,deltas)
    r2 = None
    if f2 is not None:
        _, r2, _ = structured_random(attributions,pairs,deltas,index)
    pair_rows = [dict(units=(i,j), masked_logit=logit,Aij=a,delta=d,I=d-(effects[i]+effects[j]))
                 for (i,j),logit,a,d in zip(pairs,joint,sums,deltas)]
    result.update(pairs=pair_rows,
                  F2=f2, D=f2-f1 if f1 is not None and f2 is not None else None,
                  F2_reason=reason2, random2=random_summary(r2,f2,0.0))
    return result


def filtered_original(original, excluded):
    from analyze_level2_phase2_joint_faithfulness import rho
    a = original["word_attributions"]
    effects = original["single_effects"]
    keep = [j for j in range(len(a)) if j not in excluded]
    f1, why1 = rho([a[j] for j in keep], [effects[j] for j in keep])
    kept_pairs = [p for p in original.get("pairs", []) if not excluded.intersection(p["units"])]
    f2, why2 = rho([p["Aij"] for p in kept_pairs], [p["delta"] for p in kept_pairs])
    return dict(F1=f1,F2=f2,D=f2-f1 if f1 is not None and f2 is not None else None,reason1=why1,reason2=why2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("original","removed"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original", type=Path, help="Output folder of a completed original replication")
    parser.add_argument("--include-pilot", action="store_true", help="Also emit original Phase 1-2 pairs")
    args = parser.parse_args()
    if args.condition=="removed" and (args.original is None or args.include_pilot):
        parser.error("removed requires --original and uses formal pairs only")
    if not args.out.resolve().is_relative_to(ROOT/"local_runs"):
        parser.error("Use a new output path below local_runs/; this directory is gitignored")

    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from lig_core import LIGExplainer
    from run_hashtag_removal_20261204 import index_map, transform

    labels = read_indices("frozen_labels.csv", "tweet_eval_index")
    formal = set(read_indices("level2_formal_indices.csv"))
    pilot = set(read_indices("level2_pilot_indices.csv"))
    data, tokenizer, model = match_assets()
    with (ROOT/"results/level1/per_tweet.csv").open(encoding="utf-8",newline="") as f:
        orig_valid = {int(r["test_index"]) for r in csv.DictReader(f) if r["mapping_valid"]=="True"}
    if set(labels) != {i for i,row in enumerate(data) if row["label"]==1}:
        raise ValueError("Gold-irony index set does not match the frozen labels")
    if args.condition=="removed" and any(not (args.original/f"{i}.json").is_file() for i in orig_valid):
        raise ValueError("Original run must have all mapping-valid cases")
    explainer = LIGExplainer(model,tokenizer)

    def score(text, mask_count):
        enc = tokenizer(text,return_tensors="pt",truncation=False)
        if int((enc["input_ids"]==tokenizer.mask_token_id).sum()) != mask_count:
            raise ValueError("Unexpected mask token count")
        with torch.inference_mode():
            raw = model(**enc).logits[0].tolist()
        if not all(math.isfinite(v) for v in raw):
            raise ValueError("Nonfinite inference output")
        return raw

    args.out.mkdir(parents=True, exist_ok=False)
    scope = labels if args.condition=="original" else {i:labels[i] for i in sorted(orig_valid)}
    for index, label in scope.items():
        original_text = data[index]["text"]
        text = original_text
        b, deletion, alignment = None, None, None
        if args.condition=="removed":
            original = json.loads((args.original/f"{index}.json").read_text())
            if original["test_index"] != index or original["text_sha256"] != hashlib.sha256(text.encode()).hexdigest():
                raise ValueError(f"Original provenance differs at {index}")
            units = original["units"]
            text, characters, drops, spaces = transform(text,units)
            excluded = {i for drop in drops for i in drop["old_units"]}
            b = filtered_original(original,excluded)
            deletion = dict(removed_spans=drops, removed_space_indices=spaces)
        result = collect_case(index,text,explainer,score,index in formal or (args.include_pilot and index in pilot))
        if deletion is not None:
            alignment = index_map(units,result["units"],characters,excluded)
        result.update(condition=args.condition,current_label=label["current_label"],formal=index in formal,
                      pilot=index in pilot, B=b, deletion=deletion, old_to_new=alignment,
                      text_sha256=hashlib.sha256(text.encode()).hexdigest())
        with (args.out/f"{index}.json").open("x",encoding="utf-8") as f:
            json.dump(result,f,ensure_ascii=False,allow_nan=False)
        print(f"Saved {index}",flush=True)


if __name__=="__main__":
    main()
