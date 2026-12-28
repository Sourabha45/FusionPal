import random
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from config import SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE, MAX_LENGTH, GRAD_CLIP_NORM
from module2_prompting import tokenize_example, collate_batch

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

def build_dataloader(records, tokenizer, batch_size, shuffle, max_length):
    examples = [tokenize_example(tokenizer, r["question"], r["answer"], max_length) for r in records]
    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda b: collate_batch(b, tokenizer.pad_token_id))

def train_one_epoch(model, dataloader, optimizer):
    model.train()
    losses=[]
    for batch in dataloader:
        optimizer.zero_grad()
        loss=model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], GRAD_CLIP_NORM)
        optimizer.step()
        losses.append(loss.item())
    return sum(losses)/len(losses) if losses else 0.0

def evaluate_loss(model, dataloader):
    model.eval()
    losses=[]
    with torch.no_grad():
        for batch in dataloader:
            losses.append(model(**batch).loss.item())
    return sum(losses)/len(losses) if losses else 0.0

def run_training(model, train_records, val_records, tokenizer, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE, max_length=MAX_LENGTH):
    set_seed(SEED)
    train=build_dataloader(train_records, tokenizer, batch_size, True, max_length)
    val=build_dataloader(val_records, tokenizer, batch_size, False, max_length)
    optimizer=AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    history={"train_loss":[],"val_loss":[]}
    for epoch in range(epochs):
        t=round(train_one_epoch(model,train,optimizer),4)
        v=round(evaluate_loss(model,val),4)
        history["train_loss"].append(t)
        history["val_loss"].append(v)
        print(f"epoch {epoch+1}/{epochs} train_loss={t} val_loss={v}")
    return history
