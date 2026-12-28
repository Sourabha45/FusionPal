import json
import random
import re
from pathlib import Path
from config import MIN_ANSWER_WORDS, ALLOWED_CATEGORIES, VAL_RATIO, SEED

def load_raw_records(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def clean_text(text):
    if text is None:
        return ""
    return " ".join(re.sub(r"<[^>]*>", "", str(text)).split())

def normalize_category(category):
    return "" if category is None else str(category).strip().lower()

def validate_record(record):
    if not all(k in record for k in ("category", "question", "answer")):
        return False
    return bool(clean_text(record["question"])) and len(clean_text(record["answer"]).split()) >= MIN_ANSWER_WORDS and normalize_category(record["category"]) in ALLOWED_CATEGORIES

def deduplicate(records):
    seen, result = set(), []
    for record in records:
        key = clean_text(record["question"]).lower()
        if key not in seen:
            seen.add(key)
            result.append(record)
    return result

def train_val_split(records, val_ratio, seed):
    items = list(records)
    random.Random(seed).shuffle(items)
    n = max(1, round(len(items) * val_ratio)) if items else 0
    return items[n:], items[:n]

def save_jsonl(records, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def prepare_dataset(raw_path, train_path, val_path):
    raw = load_raw_records(raw_path)
    valid = [r for r in raw if validate_record(r)]
    unique = deduplicate(valid)
    cleaned = [{"category": normalize_category(r["category"]), "question": clean_text(r["question"]), "answer": clean_text(r["answer"])} for r in unique]
    train, val = train_val_split(cleaned, VAL_RATIO, SEED)
    save_jsonl(train, train_path)
    save_jsonl(val, val_path)
    return {"raw": len(raw), "valid": len(valid), "unique": len(unique), "train": len(train), "val": len(val)}
