"""Word-level Segmentation v0.1: offline validation, without model inference.

Run from this folder: .venv/bin/python -B validate_word_units.py
Only reads the existing CSV, Arrow test cache and locally cached fast tokenizer.
CSV output has one row per tweet; nested units/tokens/anomalies are JSON cells.
All offsets are Python character offsets [start, end), on the ORIGINAL text.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pyarrow as pa
import regex
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent
MODEL = "cardiffnlp/twitter-roberta-base-irony"
VERSION = "0.1"
# Priority is implemented explicitly in segment(), not inferred from irony labels.
URL = regex.compile(r"https?://[^\s<>\"“”‘’]+|www\.[^\s<>\"“”‘’]+", regex.I)
MENTION = regex.compile(r"@[\p{L}\p{N}_]+")
HASHTAG = regex.compile(r"#[\p{L}\p{M}\p{N}_]+")
EMOTICON = regex.compile(
    r"(?:[:;=8][\-^']?[)(/\\DPpOo*]|[xX][dD]|<3|>\^<|\^[_-]?\^|"
    r"[Tt][_.-][Tt]|[oO0][_.-][oO0]|-_-)"
)
NUMBER = regex.compile(
    r"(?:[$£€¥]\s?)?\p{N}+(?:[.,:]\p{N}+)*(?:%|[aApP][mM])?"
)
WORD = regex.compile(
    r"[\p{L}\p{M}\p{N}_]+(?:['’\-‐‑][\p{L}\p{M}\p{N}_]+)*"
)
GRAPHEME = regex.compile(r"\X")
EMOJI = regex.compile(r"\p{Extended_Pictographic}|\p{Regional_Indicator}|\u20e3")
QUOTE_PAIRS = {'"': '"', "'": "'", '“': '”', '‘': '’', '«': '»'}
QUOTE_CHARS = set(QUOTE_PAIRS) | set(QUOTE_PAIRS.values())


def is_word_char(char):
    return bool(char and regex.fullmatch(r"[\p{L}\p{M}\p{N}_]", char))


def quote_end(text, start):
    """Single quote inside a word is an apostrophe, not an opening quote.

    Pair the first matching closing delimiter. Escaped ASCII quotes do not close
    a pair; apostrophes inside words do not close single-quoted spans. No nesting
    parser is implied: the outer recognized quoted span is the whole unit.
    """
    opening = text[start]
    if opening not in QUOTE_PAIRS:
        return None
    if opening in "'‘" and start and is_word_char(text[start - 1]):
        return None
    closing = QUOTE_PAIRS[opening]
    for pos in range(start + 1, len(text)):
        if text[pos] != closing:
            continue
        backslashes = 0
        prev = pos - 1
        while prev >= 0 and text[prev] == "\\":
            backslashes += 1
            prev -= 1
        if backslashes % 2:
            continue
        if closing in "'’" and is_word_char(text[pos - 1]) and (
            pos + 1 < len(text) and is_word_char(text[pos + 1])
        ):
            continue
        return pos + 1
    return None


def special_at(text, start):
    """Return (end, kind) or None. Quoted spans override their inner units."""
    match = URL.match(text, start)
    if match:
        end = match.end()
        # Conventional trailing sentence punctuation is outside a bare URL.
        # Balanced URL parentheses/brackets are retained.
        while end > start:
            char = text[end - 1]
            piece = text[start:end]
            if char in ".,!?;:'" or (
                char in ")]}"
                and piece.count(char) > piece.count({')': '(', ']': '[', '}': '{'}[char])
            ):
                end -= 1
            else:
                break
        return end, "url"
    for pattern, kind in [(MENTION, "mention"), (HASHTAG, "hashtag")]:
        match = pattern.match(text, start)
        if match:
            return match.end(), kind
    end = quote_end(text, start)
    if end is not None:
        return end, "quoted"
    match = EMOTICON.match(text, start)
    if match:
        piece = match.group()
        end = match.end()
        while text.startswith(piece, end):
            end += len(piece)
        return end, "emoticon"
    cluster = GRAPHEME.match(text, start)
    if cluster and EMOJI.search(cluster.group()):
        piece = cluster.group()
        end = cluster.end()
        while text.startswith(piece, end):
            following = GRAPHEME.match(text, end)
            if not following or following.group() != piece:
                break
            end = following.end()
        return end, "emoji"
    match = NUMBER.match(text, start)
    if match:
        # 1903project is an alphanumeric word, rather than two units.
        if match.end() == len(text) or not is_word_char(text[match.end()]):
            return match.end(), "number"
    return None


def segment(text):
    units, spaces = [], []
    pos = 0
    while pos < len(text):
        start = pos
        if text[pos].isspace():
            while pos < len(text) and text[pos].isspace():
                pos += 1
            spaces.append({"start": start, "end": pos, "text": text[start:pos]})
            continue
        special = special_at(text, pos)
        if special:
            pos, kind = special
        elif text[pos] in QUOTE_CHARS:
            pos, kind = pos + 1, "unpaired_quote"
        elif (match := WORD.match(text, pos)):
            pos, kind = match.end(), "word"
        else:
            # Merge consecutive remaining punctuation, stopping at a recognized
            # special unit, word, quote or whitespace. Hyphens here are punctuation.
            pos += 1
            while pos < len(text) and not (
                text[pos].isspace() or text[pos] in QUOTE_CHARS
                or special_at(text, pos) or WORD.match(text, pos)
            ):
                pos += 1
            kind = "punctuation"
        units.append({"unit_index": len(units), "start": start, "end": pos,
                      "text": text[start:pos], "kind": kind,
                      "token_indices": [], "token_ids": [], "tokens": []})
    return units, spaces


def feature_tags(text, units):
    tags = {u["kind"] for u in units if u["kind"] not in {"word", "punctuation"}}
    for unit in units:
        piece = unit["text"]
        if unit["kind"] == "word" and regex.search(r"['’]", piece):
            tags.add("contraction_or_possessive")
        if unit["kind"] == "word" and regex.search(r"[\-‐‑]", piece):
            tags.add("hyphenated_word")
        if unit["kind"] == "punctuation" and len(piece) > 1:
            tags.add("repeated_or_mixed_punctuation")
        if unit["kind"] == "punctuation" and piece in {"-", "‐", "‑"}:
            tags.add("standalone_hyphen")
        if unit["kind"] == "number":
            for pattern, tag in [(r"[$£€¥]", "currency"), (r"%", "percentage"),
                                 (r"\p{N}:\p{N}", "time"), (r"\p{N}\.\p{N}", "decimal")]:
                if regex.search(pattern, piece):
                    tags.add(tag)
        if unit["kind"] in {"emoji", "emoticon"}:
            if len(GRAPHEME.findall(piece)) > 1:
                tags.add("multi_character_expression")
            if unit["kind"] == "emoji" and len(GRAPHEME.findall(piece)) > 1:
                tags.add("repeated_identical_emoji")
            if unit["kind"] == "emoticon" and (match := EMOTICON.match(piece)) and match.end() < len(piece):
                tags.add("repeated_identical_emoticon")
        if unit["kind"] == "quoted" and regex.search(r"\S\s+\S", piece[1:-1]):
            tags.add("multiword_quote")
    # These also capture forms inside a quoted unit (which remains indivisible).
    if "\n" in text or "\r" in text:
        tags.add("newline")
    if regex.search(r"[^\S\r\n]{2,}", text):
        tags.add("repeated_whitespace")
    return sorted(tags)


def select_samples(rows):
    """Deterministic feature coverage, exactly 10 correct + 10 incorrect.

    At each step maximize inverse-frequency weighted gain of uncovered feature
    tags, then total feature count, then smallest original test index. The quota
    applies throughout. This is a diagnostic sample, not a random performance set.
    """
    features = []
    for row in rows:
        units, _ = segment(row["text"])
        features.append(set(feature_tags(row["text"], units)))
    frequencies = Counter(tag for tags in features for tag in tags)
    selected, covered, counts, reasons = [], set(), Counter(), {}
    for _ in range(20):
        eligible = [i for i, row in enumerate(rows)
                    if i not in selected and counts[row["correct_bool"]] < 10]
        if not eligible:
            raise ValueError("Cannot select 10 correct and 10 incorrect rows.")
        def score(i):
            gain = sum(1 / frequencies[t] for t in features[i] - covered)
            return gain, len(features[i]), -i
        chosen = max(eligible, key=score)
        reasons[chosen] = sorted(features[chosen] - covered)
        covered.update(features[chosen])
        selected.append(chosen)
        counts[rows[chosen]["correct_bool"]] += 1
    return selected, features, reasons, frequencies


def validate(text, tokenizer):
    units, spaces = segment(text)
    anomalies = []
    def issue(kind, **details):
        anomalies.append({"type": kind, **details})
    owners = [None] * len(text)
    previous_end = 0
    for unit in units:
        start, end = unit["start"], unit["end"]
        if not 0 <= start < end <= len(text) or start < previous_end:
            issue("invalid_or_overlapping_unit", unit_index=unit["unit_index"])
        if unit["text"] != text[start:end]:
            issue("unit_slice_mismatch", unit_index=unit["unit_index"])
        for char_pos in range(start, end):
            owners[char_pos] = unit["unit_index"]
        previous_end = end
        if unit["kind"] == "unpaired_quote":
            issue("unpaired_quote", unit_index=unit["unit_index"])
    for char_pos, char in enumerate(text):
        if not char.isspace() and owners[char_pos] is None:
            issue("uncovered_nonwhitespace_character", char_position=char_pos)

    encoded = tokenizer(text, return_offsets_mapping=True,
                        return_special_tokens_mask=True, truncation=False)
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
    records, covered_chars = [], set()
    for index, (token_id, token, offset, special) in enumerate(zip(
        encoded["input_ids"], tokens, encoded["offset_mapping"],
        encoded["special_tokens_mask"]
    )):
        start, end = offset
        record = {"token_index": index, "token_id": token_id, "token": token,
                  "start": start, "end": end, "text": text[start:end],
                  "special": bool(special), "unit_index": None}
        records.append(record)
        if special:
            record["status"] = "special_token_excluded"
            continue
        if not 0 <= start < end <= len(text):
            record["status"] = "invalid_or_empty_offset"
            issue(record["status"], token_index=index, offset=list(offset))
            continue
        nonspace = [p for p in range(start, end) if not text[p].isspace()]
        if not nonspace:
            record["status"] = "whitespace_only_token"
            issue(record["status"], token_index=index)
            continue
        covered_chars.update(nonspace)
        overlap = sorted({owners[p] for p in nonspace if owners[p] is not None})
        if len(overlap) > 1:
            record["status"] = "cross_boundary_token"
            issue(record["status"], token_index=index, candidate_units=overlap)
        elif len(overlap) != 1 or any(owners[p] is None for p in nonspace):
            record["status"] = "unmapped_token"
            issue(record["status"], token_index=index)
        else:
            unit = units[overlap[0]]
            # A leading/trailing whitespace offset is safe only if it contains
            # no character from another unit (including spaces inside quotes).
            other_owners = {owners[p] for p in range(start, end)
                            if owners[p] is not None and owners[p] != overlap[0]}
            if other_owners:
                record["status"] = "cross_boundary_token"
                issue(record["status"], token_index=index,
                      candidate_units=sorted(set(overlap) | other_owners))
                continue
            record["status"] = "mapped"
            record["unit_index"] = overlap[0]
            record["contains_whitespace"] = any(text[p].isspace() for p in range(start, end))
            unit["token_indices"].append(index)
            unit["token_ids"].append(token_id)
            unit["tokens"].append(token)
    for unit in units:
        if not unit["token_indices"]:
            issue("unit_without_mapped_tokens", unit_index=unit["unit_index"])
        missing = [p for p in range(unit["start"], unit["end"])
                   if not text[p].isspace() and p not in covered_chars]
        if missing:
            issue("unit_characters_without_token_coverage",
                  unit_index=unit["unit_index"], char_positions=missing)
    # No input truncation: retain every unit. Separately diagnose the old
    # baseline's 128-token setting without using its shortened text as input.
    baseline_would_truncate = len(encoded["input_ids"]) > 128
    if len(encoded["input_ids"]) > tokenizer.model_max_length:
        issue("exceeds_tokenizer_model_max_length", token_count=len(tokens))
    return {"units": units, "whitespace_spans": spaces, "token_mapping": records,
            "anomalies": anomalies, "token_count": len(tokens),
            "unit_ranges_valid": all(0 <= u["start"] < u["end"] <= len(text) for u in units),
            "unit_ranges_nonoverlapping": all(a["end"] <= b["start"] for a, b in zip(units, units[1:])),
            "actual_truncation": False,
            "would_truncate_at_baseline_128": baseline_would_truncate,
            "status": "needs_review" if anomalies else "success"}


def load_verified_rows(cache_file):
    csv_path = ROOT / "baseline_results.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    # memory_map(mode='r') and IPC stream reader do not create dataset locks.
    with pa.memory_map(str(cache_file), "r") as source:
        test_rows = pa.ipc.open_stream(source).read_all().to_pylist()
    if len(rows) != 784 or len(test_rows) != len(rows):
        raise ValueError("Expected 784 matching TweetEval irony test rows.")
    for index, (row, cached) in enumerate(zip(rows, test_rows)):
        if row["text"] != cached["text"] or int(row["true_label"]) != cached["label"]:
            raise ValueError(f"CSV/cache mismatch at test index {index}; stopped.")
        correct = int(row["true_label"]) == int(row["predicted_label"])
        if row["correct"].lower() not in {"true", "false"} or (
            row["correct"].lower() == "true"
        ) != correct:
            raise ValueError(f"Inconsistent correct field at test index {index}.")
        row["correct_bool"] = correct
    return rows, hashlib.sha256(csv_path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-arrow", type=Path, help="Existing test Arrow cache, read only")
    args = parser.parse_args()
    if args.test_arrow:
        cache = args.test_arrow
    else:
        base = Path(os.environ.get("HF_DATASETS_CACHE", Path.home() / ".cache/huggingface/datasets"))
        matches = sorted((base / "cardiffnlp___tweet_eval/irony").glob("*/*/tweet_eval-test.arrow"))
        if len(matches) != 1:
            raise SystemExit("Need exactly one existing test cache; specify --test-arrow. No download attempted.")
        cache = matches[0]
    try:
        rows, baseline_hash = load_verified_rows(cache)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True, local_files_only=True)
    except (OSError, ValueError, pa.ArrowException) as exc:
        raise SystemExit(f"Existing local data/tokenizer could not be read: {exc}\nStopped; no cache repair or download attempted.") from exc
    if not tokenizer.is_fast:
        raise SystemExit("A fast tokenizer is required; stopped.")
    selected, features, reasons, frequencies = select_samples(rows)
    results = []
    for index in selected:
        source = rows[index]
        result = validate(source["text"], tokenizer)
        result.update({"test_index": index, "text": source["text"],
                       "text_sha256": hashlib.sha256(source["text"].encode()).hexdigest(),
                       "true_label": int(source["true_label"]),
                       "predicted_label": int(source["predicted_label"]),
                       "correct": source["correct_bool"],
                       "features": sorted(features[index]),
                       "new_features_at_selection": reasons[index]})
        results.append(result)
    anomaly_counts = Counter(a["type"] for r in results for a in r["anomalies"])
    affected_counts = Counter(t for r in results for t in {a["type"] for a in r["anomalies"]})
    for kind in ["unpaired_quote", "cross_boundary_token", "unmapped_token",
                 "whitespace_only_token", "invalid_or_empty_offset", "unit_without_mapped_tokens",
                 "unit_characters_without_token_coverage", "invalid_or_overlapping_unit",
                 "unit_slice_mismatch", "uncovered_nonwhitespace_character",
                 "exceeds_tokenizer_model_max_length"]:
        anomaly_counts.setdefault(kind, 0)
        affected_counts.setdefault(kind, 0)
    coverage = Counter(t for r in results for t in r["features"])
    desired_features = {"newline", "repeated_whitespace", "repeated_identical_emoji",
                        "repeated_identical_emoticon", "decimal", "currency", "percentage", "time"}
    summary = {
        "segmentation_version": VERSION, "model": MODEL, "fast_tokenizer": True,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_backend_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "dataset": "cardiffnlp/tweet_eval", "config": "irony", "split": "test",
        "dataset_cache_read_only": str(cache), "verified_csv_rows": len(rows),
        "baseline_csv_sha256": baseline_hash, "sample_size": len(results),
        "selection_method": "Deterministic greedy inverse-frequency feature coverage; exactly 10 correct + 10 incorrect; ties: more total features, then lowest test index. Not a random or representative performance sample.",
        "test_indices_in_selection_order": selected,
        "correct_count": sum(r["correct"] for r in results),
        "incorrect_count": sum(not r["correct"] for r in results),
        "feature_counts_in_full_test": dict(sorted(frequencies.items())),
        "feature_counts_in_sample": dict(sorted(coverage.items())),
        "features_not_covered": sorted(set(frequencies) - set(coverage)),
        "desired_features_absent_from_full_test": sorted(desired_features - set(frequencies)),
        "all_original_texts_match_test_cache": True,
        "all_unit_ranges_valid": all(r["unit_ranges_valid"] for r in results),
        "all_unit_ranges_nonoverlapping": all(r["unit_ranges_nonoverlapping"] for r in results),
        "success_count": sum(r["status"] == "success" for r in results),
        "needs_review_count": sum(r["status"] == "needs_review" for r in results),
        "needs_review_indices": [r["test_index"] for r in results if r["status"] == "needs_review"],
        "anomaly_event_count": sum(anomaly_counts.values()),
        "anomaly_event_counts_by_type": dict(sorted(anomaly_counts.items())),
        "affected_tweet_counts_by_type": dict(sorted(affected_counts.items())),
        "token_status_counts": dict(Counter(t["status"] for r in results for t in r["token_mapping"])),
        "actual_truncated_tweet_count": sum(r["actual_truncation"] for r in results),
        "would_truncate_at_baseline_128_indices": [r["test_index"] for r in results if r["would_truncate_at_baseline_128"]],
        "text_preservation": "Original CSV text equals cached test text for every row; original strings are tokenized directly, with no preprocessing/reconstruction.",
        "offset_convention": "Python character [start,end); whitespace outside units retained as separate spans; quoted units may contain whitespace.",
        "mapping_policy": "Special tokens excluded. Non-special tokens assigned only when all non-whitespace characters belong to exactly one unit and no other unit overlaps the offset. Pure whitespace tokens are recorded for review, never assigned arbitrarily. Byte-level tokens may share Unicode character offsets.",
        "segmentation_details": "URL > mention > hashtag > paired quote > emoticon > emoji grapheme > number > word > punctuation. Quote units include delimiters and override inner splitting; first matching close, escaped quotes ignored, internal apostrophes preserved. Bare URL terminal .,! ?;: and apostrophe trimmed; unbalanced closing brackets trimmed. Hyphens supported: ASCII hyphen, U+2010, U+2011. Different consecutive emoji stay separate; identical complete graphemes/emoticons merge.",
        "limitations": "Diagnostic sample only. Quote pairing and bare URL trailing punctuation are explicit syntactic conventions, not semantic ground truth. Unsupported/ambiguous forms require manual inspection; mappings are never repaired by changing unit boundaries.",
    }
    # Guard existing results even though this script never opens them for writing.
    if hashlib.sha256((ROOT / "baseline_results.csv").read_bytes()).hexdigest() != baseline_hash:
        raise RuntimeError("Baseline CSV changed during validation; stopped before outputs.")
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    fields = list(results[0])
    with (output / "word_units_validation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in result.items()})
    (output / "word_units_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Selected indices (0-based): {selected}")
    print(f"10 correct / 10 incorrect; success={summary['success_count']}; needs_review={summary['needs_review_count']}")
    print("Anomaly events:", dict(anomaly_counts))
    # Show successful/failed examples and quoted/emoji cases where available.
    examples = []
    for predicate in [lambda r: "multiword_quote" in r["features"],
                      lambda r: "emoji" in r["features"],
                      lambda r: r["status"] == "needs_review",
                      lambda r: r["status"] == "success",
                      lambda r: "url" in r["features"]]:
        candidate = next((r for r in results if r not in examples and predicate(r)), None)
        if candidate:
            examples.append(candidate)
    for result in results:
        if len(examples) >= 5:
            break
        if result not in examples:
            examples.append(result)
    for result in examples:
        print(f"\n[test index {result['test_index']}] {result['status']} correct={result['correct']}")
        print("Original:", repr(result["text"]))
        for unit in result["units"]:
            print(f"  [{unit['start']}:{unit['end']}] {unit['text']!r} ({unit['kind']}) -> {list(zip(unit['token_ids'], unit['tokens']))}")
        print("Anomalies:", json.dumps(result["anomalies"], ensure_ascii=False))
        for token in result["token_mapping"]:
            if token["status"] not in {"mapped", "special_token_excluded"}:
                print("  Unassigned token:", json.dumps(token, ensure_ascii=False))
    print("\nOutputs:", output / "word_units_validation.csv",
          output / "word_units_validation_summary.json", sep="\n")


if __name__ == "__main__":
    main()
