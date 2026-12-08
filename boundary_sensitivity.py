"""Minimal boundary sensitivity experiment. Run: .venv/bin/python -B boundary_sensitivity.py

Reuses the saved 20 samples and segmentation v0.1 without modifying either.
Only the two boundary_sensitivity outputs are written (exclusive creation).
"""

from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import warnings

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="boundary-mpl-"))

import torch
from captum.attr import LayerIntegratedGradients
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import validate_word_units as segmentation


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
CSV_OUT = OUT / "boundary_sensitivity.csv"
JSON_OUT = OUT / "boundary_sensitivity_summary.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_assignment(validation):
    """Assign every non-special token once, or fail; never change boundaries.

    A cross-boundary token is assigned in FULL only to its unique quoted unit.
    A punctuation unit left with no tokens consequently has an empty-sum (zero)
    attribution. This consequence of the approximation is explicitly recorded.
    """
    units = validation["units"]
    tokens = validation["token_mapping"]
    assignments = [[] for _ in units]
    approximations, warnings_list, failures = [], [], []
    for anomaly in validation["anomalies"]:
        if anomaly["type"] == "unpaired_quote":
            warnings_list.append(anomaly)
        elif anomaly["type"] not in {"cross_boundary_token", "unit_without_mapped_tokens"}:
            failures.append(anomaly)
    cross_anomalies = {a["token_index"]: a for a in validation["anomalies"]
                       if a["type"] == "cross_boundary_token"}
    crossing_units = set()
    for token in tokens:
        if token["special"]:
            continue
        if token["status"] == "mapped":
            assignments[token["unit_index"]].append(token["token_index"])
        elif token["status"] == "cross_boundary_token":
            candidates = cross_anomalies[token["token_index"]]["candidate_units"]
            quote_units = [i for i in candidates if units[i]["kind"] == "quoted"]
            if len(quote_units) != 1:
                failures.append({"type": "no_unique_quoted_recipient", "token": token})
                continue
            recipient = quote_units[0]
            assignments[recipient].append(token["token_index"])
            crossing_units.update(candidates)
            approximations.append({**token, "assigned_unit_index": recipient,
                                   "overlapping_unit_indices": candidates,
                                   "boundary_approximation": True})
        else:
            failures.append({"type": "unassigned_non_special_token", "token": token})
    for i, assigned in enumerate(assignments):
        if not assigned and i not in crossing_units:
            failures.append({"type": "unexplained_unit_without_tokens", "unit_index": i})
    flattened = [t for assigned in assignments for t in assigned]
    expected = [t["token_index"] for t in tokens if not t["special"]]
    if sorted(flattened) != expected:
        failures.append({"type": "token_assignment_not_one_to_one"})
    return assignments, approximations, warnings_list, failures


def correlation(attributions, differences):
    if len(attributions) < 2:
        return None, "insufficient_units"
    if not all(math.isfinite(v) for v in attributions + differences):
        return None, "nonfinite_values"
    if len(set(attributions)) < 2:
        return None, "constant_attribution_sequence"
    if len(set(differences)) < 2:
        return None, "constant_logit_difference_sequence"
    result = float(spearmanr(attributions, differences).statistic)
    return (result, None) if math.isfinite(result) else (None, "undefined_spearman")


def aggregate(rows):
    valid = [r for r in rows if r["valid"]]
    values = [r["spearman"] for r in valid]
    return {"valid_tweet_count": len(valid),
            "mean_spearman": statistics.mean(values) if values else None,
            "median_spearman": statistics.median(values) if values else None,
            "valid_test_indices": [r["test_index"] for r in valid]}


def main():
    if CSV_OUT.exists() or JSON_OUT.exists():
        raise SystemExit("Sensitivity output already exists; stopped to avoid overwriting results.")
    protected = [ROOT / name for name in ["test_setup.py", "baseline.py", "captum_explain.py",
                 "baseline_results.csv", "validate_word_units.py"]]
    protected += [OUT / "word_units_validation.csv", OUT / "word_units_validation_summary.json"]
    protected_hashes = {str(p): sha(p) for p in protected}
    old_summary = json.loads((OUT / "word_units_validation_summary.json").read_text())
    if old_summary["segmentation_version"] != segmentation.VERSION:
        raise ValueError("Segmentation version differs from saved validation.")
    rows, csv_hash = segmentation.load_verified_rows(Path(old_summary["dataset_cache_read_only"]))
    if csv_hash != old_summary["baseline_csv_sha256"]:
        raise ValueError("Baseline CSV hash differs from validation.")
    with (OUT / "word_units_validation.csv").open(newline="", encoding="utf-8") as handle:
        samples = list(csv.DictReader(handle))
    indices = [int(r["test_index"]) for r in samples]
    if len(indices) != 20 or len(set(indices)) != 20 or indices != old_summary["test_indices_in_selection_order"]:
        raise ValueError("Saved 20 test indices do not match validation summary.")
    tokenizer = AutoTokenizer.from_pretrained(segmentation.MODEL, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast or hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest() != old_summary["tokenizer_backend_sha256"]:
        raise ValueError("Fast tokenizer differs from saved validation.")
    prepared = []
    for sample, index in zip(samples, indices):
        text = sample["text"]
        if text != rows[index]["text"] or hashlib.sha256(text.encode()).hexdigest() != sample["text_sha256"]:
            raise ValueError(f"Original text mismatch at {index}.")
        validation = segmentation.validate(text, tokenizer)
        for key in ["units", "token_mapping", "anomalies", "whitespace_spans"]:
            if validation[key] != json.loads(sample[key]):
                raise ValueError(f"Saved/current {key} mismatch at {index}.")
        prepared.append((sample, validation, prepare_assignment(validation)))
    print("Preflight passed: 784 CSV/cache rows; same 20 indices, raw texts, v0.1 boundaries and fast-tokenizer mappings.", flush=True)
    print("LIG: class 1, word_embeddings, n_steps=20, default Gauss-Legendre; PAD reference with BOS/EOS, original attention mask. CPU float32.", flush=True)
    # CPU avoids device-dependent kernel differences. Thread count changes only
    # execution scheduling; no precision, integration or model settings change.
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = AutoModelForSequenceClassification.from_pretrained(segmentation.MODEL, local_files_only=True)
    model.eval()

    def forward(ids, mask):
        return model(input_ids=ids, attention_mask=mask).logits

    lig = LayerIntegratedGradients(forward, model.roberta.embeddings.word_embeddings)
    results = []
    for number, (sample, validation, assignment_info) in enumerate(prepared, 1):
        assignments, approx, mapping_warnings, failures = assignment_info
        result = {"test_index": int(sample["test_index"]), "text": sample["text"],
                  "true_label": int(sample["true_label"]), "baseline_predicted_label": int(sample["predicted_label"]),
                  "target_class": 1, "has_cross_boundary_tokens": any(t["status"] == "cross_boundary_token" for t in validation["token_mapping"]),
                  "boundary_approximation": bool(approx), "boundary_tokens": approx,
                  "warnings": mapping_warnings, "errors": failures, "valid": False,
                  "spearman": None, "failure_reason": None, "unit_count": len(assignments),
                  "original_class1_logit": None, "reference_class1_logit": None,
                  "lig_convergence_delta": None, "lig_completeness_relative_error": None,
                  "attribution_conservation_error": None, "special_token_attribution_sum": None,
                  "token_attributions": [], "units": []}
        try:
            if failures:
                result["failure_reason"] = "attribution_mapping_anomaly"
            else:
                text = sample["text"]
                inputs = tokenizer(text, return_tensors="pt", truncation=False)
                ids, mask = inputs["input_ids"], inputs["attention_mask"]
                if ids[0].tolist() != [t["token_id"] for t in validation["token_mapping"]]:
                    raise ValueError("Inference tokenization differs from validated mapping.")
                if ids.shape[1] > tokenizer.model_max_length:
                    raise ValueError("Input exceeds model length; truncation prohibited.")
                reference = torch.full_like(ids, tokenizer.pad_token_id)
                reference[0, 0] = tokenizer.bos_token_id
                reference[0, -1] = tokenizer.eos_token_id
                with torch.no_grad():
                    original = forward(ids, mask)[0, 1].item()
                    reference_logit = forward(reference, mask)[0, 1].item()
                with warnings.catch_warnings(record=True) as caught:
                    attrs, convergence = lig.attribute(inputs=ids, baselines=reference,
                        additional_forward_args=(mask,), target=1, n_steps=20,
                        return_convergence_delta=True)
                result["warnings"].extend({"type": "captum_warning", "message": str(w.message)} for w in caught)
                scores = attrs.sum(dim=-1).squeeze(0).detach().tolist()
                del attrs
                if not all(math.isfinite(s) for s in scores):
                    raise ValueError("Nonfinite LIG attribution.")
                attribution_values = [sum(scores[t] for t in assigned) for assigned in assignments]
                result["original_class1_logit"] = original
                result["reference_class1_logit"] = reference_logit
                result["lig_convergence_delta"] = float(convergence.item())
                result["lig_completeness_relative_error"] = abs(convergence.item()) / max(abs(original - reference_logit), 1e-12)
                nonspecial = sum(scores[t["token_index"]] for t in validation["token_mapping"] if not t["special"])
                result["attribution_conservation_error"] = sum(attribution_values) - nonspecial
                result["special_token_attribution_sum"] = sum(scores[t["token_index"]] for t in validation["token_mapping"] if t["special"])
                result["token_attributions"] = [{**token, "signed_lig": score} for token, score in zip(validation["token_mapping"], scores)]
                for token in result["boundary_tokens"]:
                    token["signed_lig"] = scores[token["token_index"]]
                perturbed_texts = []
                for unit in validation["units"]:
                    start, end = unit["start"], unit["end"]
                    perturbed = text[:start] + tokenizer.mask_token + text[end:]
                    # Prefix and suffix remain exact, including punctuation and spaces.
                    assert perturbed[:start] == text[:start]
                    assert perturbed[start + len(tokenizer.mask_token):] == text[end:]
                    perturbed_texts.append(perturbed)
                differences, logits = [], []
                # Independent re-tokenization/forward per unit: no token-ID masking.
                with torch.no_grad():
                    for perturbed in perturbed_texts:
                        masked = tokenizer(perturbed, return_tensors="pt", truncation=False)
                        if masked["input_ids"].shape[1] > tokenizer.model_max_length:
                            raise ValueError("Masked input exceeds model length; no truncation applied.")
                        if (masked["input_ids"] == tokenizer.mask_token_id).sum().item() != 1:
                            raise ValueError("Expected exactly one mask token in perturbed text.")
                        value = forward(masked["input_ids"], masked["attention_mask"])[0, 1].item()
                        logits.append(value)
                        differences.append(original - value)
                for i, unit in enumerate(validation["units"]):
                    result["units"].append({"unit_index": i, "start": unit["start"], "end": unit["end"],
                        "text": unit["text"], "kind": unit["kind"], "assigned_token_indices": assignments[i],
                        "assigned_token_ids": [ids[0, t].item() for t in assignments[i]],
                        "attribution": attribution_values[i],
                        "zero_due_to_boundary_reassignment": not assignments[i],
                        "boundary_approximation": any(i in a["overlapping_unit_indices"] for a in approx),
                        "masked_text": perturbed_texts[i], "perturbed_class1_logit": logits[i],
                        "logit_difference": differences[i]})
                rho, reason = correlation(attribution_values, differences)
                result["spearman"], result["failure_reason"] = rho, reason
                result["valid"] = reason is None
        except Exception as exc:
            result["failure_reason"] = "computation_failed"
            result["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        results.append(result)
        print(f"{number}/20 index={result['test_index']} rho={result['spearman']} approximation={bool(approx)} failure={result['failure_reason']}", flush=True)
    a = aggregate(results)
    b = aggregate([r for r in results if not r["has_cross_boundary_tokens"]])
    difference = {key: a[key] - b[key] if a[key] is not None and b[key] is not None else None
                  for key in ["mean_spearman", "median_spearman"]}
    if any(sha(Path(p)) != value for p, value in protected_hashes.items()):
        raise RuntimeError("A protected input changed during experiment; stopped before writing.")
    summary = {"model": segmentation.MODEL, "model_revision": getattr(model.config, "_commit_hash", None),
        "model_config_sha256": hashlib.sha256(model.config.to_json_string().encode()).hexdigest(),
        "segmentation_version": segmentation.VERSION, "target_class": 1,
        "test_indices": indices, "preflight_passed": True,
        "selection": old_summary["selection_method"],
        "lig_settings": {"layer": "model.roberta.embeddings.word_embeddings", "n_steps": 20,
            "method": "gausslegendre (Captum default)", "multiply_by_inputs": True,
            "reference": "PAD token IDs, first BOS, last EOS; original attention mask",
            "return_convergence_delta": True, "device": "cpu", "dtype": str(next(model.parameters()).dtype),
            "internal_batch_size": None},
        "perturbation": "Replace exact original unit character span with one <mask>; retain all other characters, re-tokenize without truncation or preprocessing.",
        "boundary_policy": "Assign full cross-boundary token attribution to its unique quoted unit. Remaining punctuation unit may receive an empty-sum attribution of zero and is still masked/evaluated.",
        "unpaired_quote_policy": "Warning only when token mapping is otherwise complete.",
        "A_all_valid_with_approximation": a, "B_excluding_all_cross_boundary_tweets": b,
        "difference_A_minus_B": difference,
        "cross_boundary_samples": [{k: r[k] for k in ["test_index", "valid", "spearman", "boundary_tokens", "failure_reason"]}
                                    for r in results if r["has_cross_boundary_tokens"]],
        "invalid_tweets": [{"test_index": r["test_index"], "reason": r["failure_reason"], "errors": r["errors"]}
                           for r in results if not r["valid"]],
        "invalid_reason_counts": dict(Counter(r["failure_reason"] for r in results if not r["valid"])),
        "max_abs_lig_convergence_delta": max((abs(r["lig_convergence_delta"]) for r in results if r["lig_convergence_delta"] is not None), default=None),
        "max_lig_completeness_relative_error": max((r["lig_completeness_relative_error"] for r in results if r["lig_completeness_relative_error"] is not None), default=None),
        "protected_inputs_unchanged": True, "protected_input_sha256": protected_hashes,
        "versions": {"torch": torch.__version__, "captum": __import__('captum').__version__,
                     "transformers": __import__('transformers').__version__, "scipy": __import__('scipy').__version__},
        "limitations": ["Only 20 deliberately selected tweets, with two boundary cases; not population-level evidence.",
            "A vs B changes sample composition; it does not compare exact and approximate attribution on the same boundary tweet.",
            "Unchanged mean/median would not prove per-unit attribution accuracy or universal validity of the approximation.",
            "LIG retains n_steps=20 for consistency; convergence diagnostics are recorded, not tuned.",
            "Mask perturbations and LIG reference differ by design; masking may introduce distribution shift."]}
    with CSV_OUT.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        for result in results:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v
                             for k, v in result.items()})
    with JSON_OUT.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"A": a, "B": b, "A_minus_B": difference}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
