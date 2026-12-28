import torch
from config import PROMPT_TEMPLATE, SYSTEM_PROMPT, IGNORE_INDEX

def build_prompt(question):
    question = question.strip()
    return PROMPT_TEMPLATE.format(SYSTEM_PROMPT, question, system_prompt=SYSTEM_PROMPT, question=question)

def tokenize_example(tokenizer, question, answer, max_length):
    p = tokenizer(build_prompt(question), add_special_tokens=False)["input_ids"]
    a = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = (p + a)[:max_length]
    return {"input_ids": ids, "attention_mask": [1]*len(ids), "labels": ([IGNORE_INDEX]*len(p) + a)[:max_length]}

def collate_batch(batch, pad_token_id):
    n = max(len(x["input_ids"]) for x in batch)
    return {key: torch.tensor([x[key] + [pad]*(n-len(x[key])) for x in batch], dtype=torch.long) for key,pad in (("input_ids",pad_token_id),("attention_mask",0),("labels",IGNORE_INDEX))}
