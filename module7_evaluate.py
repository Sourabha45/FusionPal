import re
from collections import Counter

def normalize_tokens(text):
    return re.findall(r"\b\w+\b",text.lower())

def token_f1(prediction,reference):
    p=normalize_tokens(prediction)
    r=normalize_tokens(reference)
    if not p and not r: return 1.0
    if not p or not r: return 0.0
    common=sum((Counter(p)&Counter(r)).values())
    if not common: return 0.0
    precision=common/len(p)
    recall=common/len(r)
    return round(2*precision*recall/(precision+recall),4)

def evaluate_assistant(assistant,records):
    if not records:
        return {"num_samples":0,"avg_f1":0.0,"in_domain_rate":0.0}
    results=[assistant.answer(r["question"]) for r in records]
    return {"num_samples":len(records),"avg_f1":round(sum(token_f1(a["answer"],r["answer"]) for a,r in zip(results,records))/len(records),4),"in_domain_rate":round(sum(bool(a["in_domain"]) for a in results)/len(records),4)}
