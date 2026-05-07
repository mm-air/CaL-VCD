import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

MODEL_ID = "llava-hf/llava-1.5-7b-hf"

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map="auto",
)
model.eval()

@torch.no_grad()
def next_token_logits(image: Image.Image, text: str):
    inputs = processor(
        images=image,
        text=text,
        return_tensors="pt"
    ).to(model.device)

    outputs = model(**inputs)
    logits = outputs.logits[:, -1, :]
    return logits


def topk_tokens(logits, k=10):
    values, ids = torch.topk(logits, k=k, dim=-1)
    toks = processor.tokenizer.batch_decode(ids[0])
    return list(zip(ids[0].tolist(), toks, values[0].tolist()))





image = Image.open("dog.jpg").convert("RGB")

prompt = "USER: <image>\nDescribe the image in detail.\nASSISTANT:"
logits = next_token_logits(image, prompt)

for tid, tok, val in topk_tokens(logits, k=20):
    print(tid, repr(tok), val)