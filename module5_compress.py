import io
import torch
import torch.nn as nn

def merge_lora(peft_model):
    return peft_model.merge_and_unload()

def quantize_model(model):
    model.eval()
    return torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

def model_size_mb(model):
    buffer=io.BytesIO()
    torch.save(model.state_dict(),buffer)
    return round(buffer.getbuffer().nbytes/(1024*1024),2)

def compression_report(original_model,quantized_model):
    original=model_size_mb(original_model)
    quantized=model_size_mb(quantized_model)
    return {"original_mb":original,"quantized_mb":quantized,"reduction_pct":round(100*(original-quantized)/original,2) if original else 0.0}
