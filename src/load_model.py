import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

#By default, llava performs greedy decoding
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

##Test

# logits = next_token_logits(image, prompt)
# for tid, tok, val in topk_tokens(logits, k=10):
#     print(tid, repr(tok), val)


## Test 2

# import time
# while True:
#     logits = next_token_logits(image, prompt)
#     values, ids = torch.topk(logits, k=1, dim=-1)
#     toks = processor.tokenizer.batch_decode(ids[0])
#     prompt += toks[0]
#     print(toks[0])
#     time.sleep(0.5)




################################
####### VERY SIMPLE WORD-TYPE CLASSIFIER



STOPWORDS = {
    "the", "a", "an", "and", "of", "in", "is", "are", "to", "with",
    ".", ",", ":", ";", " "
}

COLOUR_WORDS = {
    "red", "blue", "green", "yellow", "black", "white", "brown",
    "gray", "grey", "orange", "pink", "purple"
}

RELATION_WORDS = {
    "on", "under", "above", "below", "behind", "beside", "near",
    "next", "inside", "outside", "holding", "wearing", "riding",
    "carrying", "eating", "looking", "watching", "sitting", "standing",
    "lying", "covering", "touching"
}

# VERY crude. Later replace with object vocabulary from COCO / VG / AMBER.
OBJECT_HINT_WORDS = {
    "man", "woman", "person", "dog", "cat", "car", "bus", "truck",
    "bike", "table", "chair", "shirt", "hat", "umbrella", "ball",
    "tree", "building", "plate", "cup", "phone"
}


def clean_token(tok: str) -> str:
    tok = tok.strip()
    tok = tok.replace("▁", "").replace("Ġ", "")
    tok = tok.lower()
    return tok


#Classifies it to either object, attribute (for now, im just having colour as an attribute, expand later), or relation
def classify_token(tok: str):
    t = clean_token(tok)

    if t in STOPWORDS or t == "":
        return None

    if t in COLOUR_WORDS:
        return "colour_attribute"

    if t in RELATION_WORDS:
        return "relation"

    if t in OBJECT_HINT_WORDS:
        return "object"

    return None


#In top-k candidate tokens, find what type each token candidate is
def route_types_from_topk(logits, k=10):
    probs = F.softmax(logits, dim=-1)
    candidates = topk_tokens(logits, k=k)

    grouped = {}   # type -> list of candidate dicts
    mass_by_type = {}

    for token_id, tok, score in candidates:
        ctype = classify_token(tok)
        if ctype is None:
            continue

        p = probs[0, token_id].item()

        if ctype not in grouped:
            grouped[ctype] = []
            mass_by_type[ctype] = 0.0

        grouped[ctype].append({
            "token_id": token_id,
            "token_str": tok,
            "logit": score,
            "prob": p,
        })
        mass_by_type[ctype] += p

    return grouped, mass_by_type

#mass_by_type isnt really needed, it just shows, based on top-k, how the probability is split i.e. sum the probabilities of the top-k and see what group is shown as top i.e. "object": 0.24, "colour_attribute": 0.11



################################
################ SIMPLE PERTUBATION TYPES


from PIL import ImageFilter, ImageOps
import numpy as np

#START WITH 3 SIMPLE PERTUBATION TYPES, EXPAND MUCH LATER

def perturb_for_type(image: Image.Image, claim_type: str) -> Image.Image:
    if claim_type == "object":
        # Standard-ish VCD style: degrade global visual evidence.
        return image.filter(ImageFilter.GaussianBlur(radius=8))

    if claim_type == "colour_attribute":
        # Destroy colour evidence.
        return ImageOps.grayscale(image).convert("RGB")

    if claim_type == "relation":
        # Temporary crude placeholder.
        # Later replace with subject-object union mask / interaction region shuffle.
        return center_mask(image, mask_ratio=0.45)

    return image


# VERY crude prototype for RELATION masking. 
# Basically just masks the middle of an image (a likely area where a relation would be)
def center_mask(image: Image.Image, mask_ratio=0.4) -> Image.Image:
    arr = np.array(image).copy()
    h, w = arr.shape[:2]

    mh, mw = int(h * mask_ratio), int(w * mask_ratio)
    y1 = (h - mh) // 2
    x1 = (w - mw) // 2
    y2 = y1 + mh
    x2 = x1 + mw

    arr[y1:y2, x1:x2] = 127
    return Image.fromarray(arr)


################################
####### CONTRASTIVE DECODING SCORE

import torch.nn.functional as F

#Simple contrastive score (same as VCD really)
def contrastive_adjust(original_logits, counter_logits, alpha=1.0):
    logp_o = F.log_softmax(original_logits, dim=-1)
    logp_c = F.log_softmax(counter_logits, dim=-1)

    visual_dependence = logp_o - logp_c
    adjusted = original_logits + alpha * visual_dependence
    return adjusted



#Full decoding step
##########PROBS REMOVE mass_by_type FROM THIS AND route_types_from_topk, ITS AN ADDITIONAL THING WHICH IS JUST MESSY
@torch.no_grad()
def decode_step_type_conditioned_multi(
    image,
    text,
    alpha=1.0,
    topk_route=10,
    max_active_types=3, #All types
    min_type_mass=0.0,
):
    logits_o = next_token_logits(image, text) #get original logits
    logp_o = F.log_softmax(logits_o, dim=-1) #convert to log_p

    #FInd what type each logit is
    grouped, mass_by_type = route_types_from_topk(logits_o, k=topk_route)

    if not grouped:
        final_logits = logits_o
        debug = {
            "triggered": False,
            "active_types": [],
            "mass_by_type": {},
            "grouped_tokens": {},
        }
    else:
        # Keep only active types above threshold
        active_types = [
            ctype for ctype, mass in mass_by_type.items()
            if mass >= min_type_mass
        ]

        # Sort by descending probability mass
        active_types = sorted(
            active_types,
            key=lambda t: mass_by_type[t],
            reverse=True
        )

        # Cap the number of types
        active_types = active_types[:max_active_types]

        # Start from original logits
        final_logits = logits_o.clone()

        # Keep logs
        cf_debug = {}

        for ctype in active_types: #loop through all hallucination types
            cf_image = perturb_for_type(image, ctype) #check what type it is
            logits_c = next_token_logits(cf_image, text) #get contrastive logit
            logp_c = F.log_softmax(logits_c, dim=-1) #convert to log_p

            cf_debug[ctype] = {
                "tokens": [x["token_str"] for x in grouped[ctype]],
                "token_ids": [x["token_id"] for x in grouped[ctype]],
            }

            # Apply correction ONLY to candidate tokens of this type i.e. apply object VCD to only token candidates which were classed as objects
            for item in grouped[ctype]:
                tid = item["token_id"]
                vd = (logp_o[0, tid] - logp_c[0, tid]).item()

                final_logits[0, tid] = logits_o[0, tid] + alpha * (logp_o[0, tid] - logp_c[0, tid])

                # Save the dependence score for debugging
                item["visual_dependence"] = vd

        debug = {
            "triggered": True,
            "active_types": active_types,
            "mass_by_type": {t: mass_by_type[t] for t in active_types},
            "grouped_tokens": grouped,
            "cf_debug": cf_debug,
        }

    next_id = torch.argmax(final_logits, dim=-1).item()
    next_tok = processor.tokenizer.decode([next_id])

    return next_id, next_tok, debug


def generate_type_conditioned_multi(
    image,
    prompt,
    max_new_tokens=80,
    alpha=1.0,
    topk_route=10,
    max_active_types=2,
    min_type_mass=0.0,
):
    text = prompt
    generated = []
    logs = []

    eos_id = processor.tokenizer.eos_token_id

    for step in range(max_new_tokens):
        next_id, next_tok, debug = decode_step_type_conditioned_multi(
            image=image,
            text=text,
            alpha=alpha,
            topk_route=topk_route,
            max_active_types=max_active_types,
            min_type_mass=min_type_mass,
        )

        generated.append(next_tok)
        text += next_tok

        debug["step"] = step
        debug["chosen_token"] = next_tok
        logs.append(debug)

        if next_id == eos_id:
            break

    return "".join(generated), logs

# #See what the topk tokens are
# #Returns words which fall into one of these 3 types of possible hallucinations
# def route_from_topk(logits, k=10):
#     candidates = topk_tokens(logits, k=k)
#     for token_id, tok, score in candidates:
#         ctype = classify_token(tok)
#         if ctype is not None:
#             return ctype, token_id, tok
#     return None, None, None


# #Full decoding step
# @torch.no_grad()
# def decode_step_type_conditioned(image, text, alpha=1.0, topk_route=10):
#     logits_o = next_token_logits(image, text)

#     #Find topk token logits and classify their types. When there is one found
#     claim_type, trigger_id, trigger_tok = route_from_topk(logits_o, k=topk_route)

#     if claim_type is None: #no object, attribute, or relation found
#         final_logits = logits_o
#         debug = {
#             "triggered": False,
#             "claim_type": None,
#             "trigger_token": None,
#         }
#     else: #an object, attribute, or relation has been found
#         cf_image = perturb_for_type(image, claim_type)
#         logits_c = next_token_logits(cf_image, text)

#         final_logits = contrastive_adjust(logits_o, logits_c, alpha=alpha) #adjust logits based on finding difference between logits and noisy logits

#         debug = {
#             "triggered": True,
#             "claim_type": claim_type, #save claim type (i.e. object, attribute, hallucination)
#             "trigger_token": trigger_tok,
#         }

#     next_id = torch.argmax(final_logits, dim=-1).item()
#     next_tok = processor.tokenizer.decode([next_id])

#     return next_id, next_tok, debug


# The full generation loop.
# def generate_type_conditioned(
#     image,
#     prompt,
#     max_new_tokens=80,
#     alpha=1.0,
#     topk_route=10,
# ):
#     text = prompt
#     generated = []
#     logs = []

#     eos_id = processor.tokenizer.eos_token_id

#     for step in range(max_new_tokens): #loops for max_new_tokens, and then breaks if eos_id is the next token 
#         next_id, next_tok, debug = decode_step_type_conditioned( #for each token, performs the contrastive decoding
#             image=image,
#             text=text,
#             alpha=alpha,
#             topk_route=topk_route,
#         )

#         generated.append(next_tok)
#         text += next_tok

#         debug["step"] = step
#         debug["chosen_token"] = next_tok
#         logs.append(debug)

#         if next_id == eos_id:
#             break

#     return "".join(generated), logs



# ## Test

# caption, logs = generate_type_conditioned(
#     image=image,
#     prompt=prompt,
#     max_new_tokens=80,
#     alpha=1.0,
# )

# print(caption)

# for row in logs:
#     if row["triggered"]:
#         print(row)



caption, logs = generate_type_conditioned_multi(
    image=image,
    prompt=prompt,
    max_new_tokens=80,
    alpha=1.0,
    topk_route=10,
    max_active_types=2,
    min_type_mass=0.0,
)

print(caption)

for row in logs:
    if row["triggered"]:
        print("STEP:", row["step"])
        print("CHOSEN:", repr(row["chosen_token"]))
        print("ACTIVE TYPES:", row["active_types"])
        print("MASS:", row["mass_by_type"])
        print()



#CURRENT
#For a given step, get the top-k tokens, loop through them descending, 
# and the first one to be either a object, attribute, or relation, that is what
# the whole step is treated as

#Good because its simple, but bad because its treating tokens unevenly
#i.e. for a timestep, the 1st token may be classed as object, and the 2nd as an attribute
#       this means that with this system, object CD would be done, and may boost it, and attribute may have been more appropriate


#POTENTIAL 1 (DONT DO THIS)
#Choose only the dominant type (classify top-k tokens and choose the type with the highest probability mass)
#Basicall, within the top-k candidate tokens, sum up the probabilities for each word type, and 
# then whichever has the highest, choose that VCD
# i.e. colour mass = 0.05, object mass = 0.31, relation mass = 0.04
#PROBLEM HOWEVER, EXAMPKE: object mass = 0.24, relation mass = 0.21, colour mass = 0.19
#These are very close, If the hallucination risk is in the relation candidate, it may miss it



##POTENTIAL 2 (BETTER, THIS WILL BE YOUR PLAN)
#ITS ACC KIND OF GOOD

#per-token correction, where you do not choose one route for the whole step. 
# Instead, you classify each top-k candidate and apply the appropriate counterfactual score only 
# to that candidate or candidate group

# i.e. For a given timestep, Top-k tokens contains:
# shirt,    → object
# hat,      → object
# red,      → attribute
# blue,     → attribute
# black     → attribute
#This means that two of the three types of VCD would be ran (no relation word types at this time step). one perturbation per word type.
#basically, both object and attribute VCD are done for the current step
# BUT, the results from object VCD is ONLY applied to the shirt and hat token candidates,
# and the results from attribute VCD is only applied to red, blue, and black
#This makes the final probability distribution a mix

#so object VCD will still be done to red blue and black (along with every other token in its 50k dictionairy), it just wont be used, 
# and attribute vcd will be applied to shirt and hat (along with every other token) it just wont be used, 
# it will only apply the one its suited to

#Think of it like this: do original passthrough, then whatever word types the topk candidates are, 
# do up to 3 more passthroughs for object, attribute, and relation
# Then, based on each candidates word type, find the final logit with their respective type

# Example:
# Top-k candidates at timestep t:
# shirt  → object
# hat    → object
# red    → attribute
# blue   → attribute
# black  → attribute

# Active types:
# object, attribute

# Counterfactual passes:
# 1. object pass
# 2. attribute pass

# 1. Run object VCD by passing in prompt and noisy image, get the logits, and get the logit values for the logits in the original passthrough (shirt and hat)
# 2. Run object VCD by passing in prompt and noisy (i.e. greyscale) image, get the logits, and get the logit values for the logits in the original passthrough (red, blue, black)

# Corrections:
# shirt  ← original logit + α · object contrastive score
# hat    ← original logit + α · object contrastive score
# red    ← original logit + α · attribute contrastive score
# blue   ← original logit + α · attribute contrastive score
# black  ← original logit + α · attribute contrastive score



#This is ACC GOOD, cant believe i basically thought of it haha

##THIS IS YOUR PAPER 1 GOAL ^^^^^^




# At each decoding step, we group top-k candidate tokens by visual-commitment type 
# and compute only the counterfactual views needed for active types. 
# Each counterfactual distribution is then applied only to candidates whose semantics match that perturbation.
# That is more specific than “adaptive VCD” and distinguishes it from VACoDe/VGS/CATCH.