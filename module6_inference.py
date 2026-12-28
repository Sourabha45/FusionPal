import re
import time
import torch
from config import DOMAIN_KEYWORDS, RESPONSE_MARKER, REFUSAL_MESSAGE, FALLBACK_MESSAGE
from module2_prompting import build_prompt

def is_in_domain(question):
    words=set(re.findall(r"\b\w+\b",question.lower()))
    return any(k.lower() in words for k in DOMAIN_KEYWORDS)

def extract_answer(text):
    if RESPONSE_MARKER in text:
        text=text.rsplit(RESPONSE_MARKER,1)[-1]
    return text.split("###",1)[0].strip()

class DomainAssistant:
    def __init__(self,model,tokenizer,max_new_tokens):
        self.model=model
        self.tokenizer=tokenizer
        self.max_new_tokens=max_new_tokens

    def generate(self,question):
        inputs=self.tokenizer(build_prompt(question),return_tensors="pt")
        with torch.no_grad():
            output=self.model.generate(**inputs,max_new_tokens=self.max_new_tokens,do_sample=False,pad_token_id=self.tokenizer.pad_token_id)
        new_tokens=output[0][inputs["input_ids"].shape[1]:]
        return extract_answer(self.tokenizer.decode(new_tokens,skip_special_tokens=True))

    def answer(self,question):
        if not question.strip():
            raise ValueError("Question must not be empty")
        if not is_in_domain(question):
            return {"answer":REFUSAL_MESSAGE,"in_domain":False,"latency_ms":0.0}
        start=time.perf_counter()
        text=self.generate(question) or FALLBACK_MESSAGE
        return {"answer":text,"in_domain":True,"latency_ms":float((time.perf_counter()-start)*1000)}
