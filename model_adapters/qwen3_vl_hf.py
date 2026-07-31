from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image

from .base import AdapterOutput


class Qwen3VLHFAdapter:
    """HF Qwen3-VL/Qwen-VL adapter for the CaL-VCD core.

    This adapter targets Qwen3-VL Hugging Face checkpoints using the official
    ``Qwen3VLForConditionalGeneration`` class.

    The local counterfactual heatmap uses decoder attention from the candidate
    continuation token to Qwen image placeholder token positions.  The returned
    vector is reshaped with image_grid_thw when available, accounting for the
    Qwen visual merge size.
    """

    IMAGE_TOKEN_STRINGS = [
        "<|image_pad|>",
        "<|vision_pad|>",
        "<image>",
    ]

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        device_map: str = "auto",
        torch_dtype: Optional[str] = "bfloat16",
        trust_remote_code: bool = True,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        attn_implementation: Optional[str] = None,
    ):
        self.model_id = model_id
        self.device_map = device_map
        self.torch_dtype_name = torch_dtype
        self.trust_remote_code = trust_remote_code
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.attn_implementation = attn_implementation

        self.processor = None
        self.tokenizer = None
        self.model = None
        self.model_input_device = None
        self.loaded_with_attentions = False
        self.lm_head = None
        self.language_norm = None

    # ------------------------------------------------------------------
    # Loading / dtype
    # ------------------------------------------------------------------

    def _dtype(self):
        if self.torch_dtype_name in {None, "auto"}:
            return "auto"
        key = str(self.torch_dtype_name).lower()
        if key in {"float16", "fp16", "half"}:
            return torch.float16
        if key in {"bfloat16", "bf16"}:
            return torch.bfloat16
        if key in {"float32", "fp32"}:
            return torch.float32
        raise ValueError(f"Unknown torch_dtype={self.torch_dtype_name}")

    def _model_class(self):
        """Return the official Hugging Face Qwen3-VL generation class."""
        try:
            from transformers import Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "Qwen3-VL requires a Transformers release that provides "
                "Qwen3VLForConditionalGeneration."
            ) from exc
        return Qwen3VLForConditionalGeneration, "Qwen3VLForConditionalGeneration"

    def load(self, require_attentions: bool = False) -> None:
        if self.model is not None:
            if require_attentions and not self.loaded_with_attentions:
                raise RuntimeError(
                    "Adapter already loaded without attentions. Start a fresh process "
                    "or call load(require_attentions=True) first."
                )
            return

        from transformers import AutoProcessor

        proc_kwargs: Dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if self.min_pixels is not None:
            proc_kwargs["min_pixels"] = int(self.min_pixels)
        if self.max_pixels is not None:
            proc_kwargs["max_pixels"] = int(self.max_pixels)
        self.processor = AutoProcessor.from_pretrained(self.model_id, **proc_kwargs)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

        model_cls, model_cls_name = self._model_class()
        kwargs: Dict[str, Any] = {
            "device_map": self.device_map,
            "trust_remote_code": self.trust_remote_code,
        }
        dtype = self._dtype()
        if dtype != "auto":
            kwargs["torch_dtype"] = dtype
        if require_attentions:
            kwargs["attn_implementation"] = "eager"
        elif self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation

        try:
            self.model = model_cls.from_pretrained(self.model_id, **kwargs)
        except TypeError:
            # Older Auto classes may not accept trust_remote_code or attn_implementation.
            kwargs.pop("attn_implementation", None)
            self.model = model_cls.from_pretrained(self.model_id, **kwargs)
        self.model.eval()
        self.loaded_with_attentions = bool(require_attentions)
        self.model_input_device = next(self.model.parameters()).device
        self.lm_head = self.get_lm_head()
        self.language_norm = self.get_language_norm()
        self.model_class_name = model_cls_name

    # ------------------------------------------------------------------
    # Prompt handling
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_image_tags(text: str) -> str:
        for tag in ["<image>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>"]:
            text = text.replace(tag, "")
        return text.strip()

    def _split_universal_prompt(self, text: str) -> Tuple[str, str]:
        """Return (user question, generated assistant prefix) from common formats."""
        text = str(text).strip()
        assistant_prefix = ""

        # Qwen chat-template format, if build_prompt() was used.
        qwen_markers = ["<|im_start|>assistant", "<|im_start|> assistant"]
        for marker in qwen_markers:
            if marker in text:
                before, after = text.split(marker, 1)
                assistant_prefix = after
                if assistant_prefix.startswith("\n"):
                    assistant_prefix = assistant_prefix[1:]
                text = before
                break

        # LLaVA/common runner format.
        for marker in ["ASSISTANT:", "Assistant:", "###Assistant:"]:
            if marker in text:
                before, after = text.split(marker, 1)
                text = before
                assistant_prefix = after
                break

        for marker in ["USER:", "User:", "###Human:"]:
            if marker in text:
                text = text.split(marker, 1)[-1]

        # If a Qwen user segment remains, keep its content after role line.
        if "<|im_start|>user" in text:
            text = text.split("<|im_start|>user", 1)[-1]
        text = text.replace("<|im_end|>", "")
        question = self._strip_image_tags(text)
        return question.strip(), assistant_prefix

    def _build_messages(self, question: str, image: Image.Image):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]

    def _chat_text_and_images(self, image: Image.Image, text: str) -> Tuple[str, List[Image.Image], Any]:
        question, assistant_prefix = self._split_universal_prompt(text)
        messages = self._build_messages(question, image)

        if hasattr(self.processor, "apply_chat_template"):
            chat_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            chat_text = f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n"

        if assistant_prefix:
            chat_text = chat_text + assistant_prefix

        # qwen_vl_utils is optional.  It handles file paths/videos; for PIL-only
        # benchmark inputs, falling back to [image] is usually sufficient.
        try:
            from qwen_vl_utils import process_vision_info  # type: ignore

            image_inputs, video_inputs = process_vision_info(messages)
            if image_inputs is None:
                image_inputs = [image]
            return chat_text, image_inputs, video_inputs
        except Exception:
            return chat_text, [image], None

    def build_prompt(self, user_prompt: str) -> str:
        # For manual calls, return a plain text shell.  _prepare_inputs() will
        # always rebuild the proper Qwen chat template with the actual image.
        question, prefix = self._split_universal_prompt(user_prompt)
        return f"USER: <image>\n{question}\nASSISTANT:{prefix}"

    def _prepare_inputs(self, image: Image.Image, text: str):
        self.load(require_attentions=False)
        if image.mode != "RGB":
            image = image.convert("RGB")
        chat_text, image_inputs, video_inputs = self._chat_text_and_images(image, text)

        try:
            inputs = self.processor(
                text=[chat_text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
        except TypeError:
            inputs = self.processor(
                text=[chat_text],
                images=image_inputs,
                padding=True,
                return_tensors="pt",
            )

        moved = {}
        for k, v in inputs.items():
            moved[k] = v.to(self.model_input_device) if torch.is_tensor(v) else v
        return moved

    # ------------------------------------------------------------------
    # Forward methods
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _forward(self, image, text: str, *, hidden: bool = False, attentions: bool = False) -> AdapterOutput:
        self.load(require_attentions=attentions)
        inputs = self._prepare_inputs(image, text)
        outputs = self.model(
            **inputs,
            output_hidden_states=hidden,
            output_attentions=attentions,
            return_dict=True,
            use_cache=False,
        )
        if attentions and (getattr(outputs, "attentions", None) is None or len(outputs.attentions) == 0):
            raise RuntimeError("No decoder attentions returned. Try loading with attn_implementation='eager'.")
        return AdapterOutput(
            logits=outputs.logits[:, -1, :],
            hidden_states=outputs.hidden_states if hidden else None,
            attentions=outputs.attentions if attentions else None,
            input_ids=inputs.get("input_ids"),
            inputs=inputs,
            raw_outputs=outputs,
        )

    def forward_logits(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=False, attentions=False)

    def forward_logits_hidden(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=True, attentions=False)

    def forward_logits_attn(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=False, attentions=True)

    # ------------------------------------------------------------------
    # Tokenization / LM projection
    # ------------------------------------------------------------------

    def decode_token(self, token_id: int) -> str:
        self.load(require_attentions=False)
        return self.tokenizer.decode([int(token_id)])

    def decode_ids(self, token_ids: list[int]) -> str:
        self.load(require_attentions=False)
        return self.tokenizer.decode(
            [int(x) for x in token_ids],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def eos_token_id(self) -> Optional[int]:
        self.load(require_attentions=False)
        return getattr(self.tokenizer, "eos_token_id", None)

    def get_lm_head(self):
        if hasattr(self.model, "get_output_embeddings"):
            lm_head = self.model.get_output_embeddings()
            if lm_head is not None:
                return lm_head
        for chain in [
            ("lm_head",),
            ("language_model", "lm_head"),
            ("model", "lm_head"),
        ]:
            obj = self.model
            ok = True
            for name in chain:
                if not hasattr(obj, name):
                    ok = False
                    break
                obj = getattr(obj, name)
            if ok and obj is not None:
                return obj
        raise AttributeError("Could not find LM head for Qwen-VL model.")

    def get_language_norm(self):
        chains = [
            ("model", "norm"),
            ("language_model", "model", "norm"),
            ("language_model", "norm"),
        ]
        for chain in chains:
            obj = self.model
            ok = True
            for name in chain:
                if not hasattr(obj, name):
                    ok = False
                    break
                obj = getattr(obj, name)
            if ok and obj is not None:
                return obj
        return None

    @staticmethod
    def _module_device(module: torch.nn.Module) -> torch.device:
        return next(module.parameters()).device

    def hidden_state_to_logits(self, hidden_state: torch.Tensor) -> torch.Tensor:
        last_hidden = hidden_state[:, -1, :]
        if self.language_norm is not None:
            last_hidden = last_hidden.to(self._module_device(self.language_norm))
            last_hidden = self.language_norm(last_hidden)
        last_hidden = last_hidden.to(self._module_device(self.lm_head))
        return self.lm_head(last_hidden)

    # ------------------------------------------------------------------
    # Visual attention map
    # ------------------------------------------------------------------

    def _image_token_ids(self) -> List[int]:
        ids = []
        cfg = getattr(self.model, "config", None)
        for name in ["image_token_id", "vision_token_id", "image_token_index"]:
            val = getattr(cfg, name, None)
            if isinstance(val, int):
                ids.append(int(val))
        tok = self.tokenizer
        for token in self.IMAGE_TOKEN_STRINGS:
            try:
                val = tok.convert_tokens_to_ids(token)
                if isinstance(val, int) and val >= 0:
                    ids.append(int(val))
            except Exception:
                pass
        # Preserve order but remove duplicates.
        out = []
        for x in ids:
            if x not in out:
                out.append(x)
        return out

    def _image_token_positions(self, output: AdapterOutput) -> torch.Tensor:
        inputs = output.inputs or {}
        modality_ids = inputs.get("mm_token_type_ids")
        if torch.is_tensor(modality_ids) and modality_ids.numel() > 0:
            positions = (modality_ids[0] == 1).nonzero(as_tuple=True)[0]
            if positions.numel() > 0:
                return positions

        input_ids = output.input_ids
        if input_ids is None:
            raise RuntimeError("Qwen3-VL output has no input_ids or image modality mask.")
        ids = self._image_token_ids()
        if not ids:
            raise RuntimeError("Could not determine Qwen3-VL image token id.")
        mask = torch.zeros_like(input_ids[0], dtype=torch.bool)
        for token_id in ids:
            mask |= input_ids[0] == int(token_id)
        positions = mask.nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            raise RuntimeError(f"No Qwen3-VL image token positions found for token ids {ids}")
        return positions

    def _merge_size(self) -> int:
        for obj in [
            getattr(self.processor, "image_processor", None),
            getattr(getattr(self.model, "config", None), "vision_config", None),
            getattr(self.model, "visual", None),
        ]:
            if obj is None:
                continue
            for name in ["merge_size", "spatial_merge_size", "spatial_merge_unit"]:
                val = getattr(obj, name, None)
                if isinstance(val, int) and val > 0:
                    return int(val)
        return 2

    @staticmethod
    def _factor_grid(n: int) -> Tuple[int, int]:
        root = int(math.sqrt(n))
        best = (1, n)
        best_gap = n
        for h in range(1, root + 1):
            if n % h == 0:
                w = n // h
                gap = abs(w - h)
                if gap < best_gap:
                    best = (h, w)
                    best_gap = gap
        return best

    def _grid_from_inputs(self, output: AdapterOutput, n_tokens: int) -> Tuple[int, int, Dict[str, Any]]:
        info: Dict[str, Any] = {}
        inputs = output.inputs or {}
        grid = inputs.get("image_grid_thw")
        if torch.is_tensor(grid) and grid.numel() >= 3:
            vals = grid.detach().cpu().view(-1, 3)[0].tolist()
            t, gh, gw = [int(x) for x in vals]
            info["image_grid_thw"] = [t, gh, gw]
            if t <= 0:
                t = 1
            # For single images, token count is often gh*gw/merge_size^2.
            if gh * gw == n_tokens:
                return gh, gw, info
            m = self._merge_size()
            if gh % m == 0 and gw % m == 0 and (gh // m) * (gw // m) * t == n_tokens:
                info["spatial_merge_size"] = m
                return gh // m, gw // m, info
            if t > 1 and gh * gw * t == n_tokens:
                info["temporal_collapsed"] = True
                return gh, gw * t, info
        h, w = self._factor_grid(int(n_tokens))
        info["grid_fallback"] = "factor_grid"
        return h, w, info

    def _image_attention_vector_for_layer(self, output: AdapterOutput, layer_idx: int):
        if output.attentions is None:
            return None
        try:
            positions = self._image_token_positions(output)
            attn = output.attentions[layer_idx][0]  # [heads, query_len, key_len]
        except (RuntimeError, IndexError):
            return None
        query_len = attn.shape[-2]
        key_len = attn.shape[-1]
        valid_positions = positions[positions < key_len]
        if valid_positions.numel() == 0:
            return None
        valid_positions = valid_positions.to(attn.device)
        q = torch.tensor([query_len - 1], dtype=torch.long, device=attn.device)
        image_attn = attn[:, q, :][:, :, valid_positions].mean(dim=(0, 1))
        image_attn = image_attn.detach().float().cpu()
        return image_attn / (image_attn.sum() + 1e-8)

    def visual_attention_map(self, output: AdapterOutput, candidate_token_id: int, text: str, cfg: Any):
        layers = cfg.localized_counterfactual_attention_layers
        if isinstance(layers, str):
            layers = [int(x.strip()) for x in layers.split(",") if x.strip()]
        layer_maps = []
        for layer_idx in layers:
            vec = self._image_attention_vector_for_layer(output, int(layer_idx))
            if vec is not None:
                layer_maps.append(vec)
        if not layer_maps:
            return None, {"attention_reason": "no_layer_maps", "adapter": "qwen3_vl_hf"}
        stacked = torch.stack(layer_maps, dim=0)
        patch_attn = stacked.max(dim=0).values if str(cfg.localized_counterfactual_layer_aggregation) == "max" else stacked.mean(dim=0)
        n_tokens = int(patch_attn.numel())
        gh, gw, grid_info = self._grid_from_inputs(output, n_tokens)
        if gh * gw != n_tokens:
            return None, {
                "attention_reason": "grid_token_mismatch",
                "adapter": "qwen3_vl_hf",
                "n_image_tokens": n_tokens,
                "grid_h": gh,
                "grid_w": gw,
                **grid_info,
            }
        heatmap = patch_attn.reshape(gh, gw).numpy()
        heatmap = heatmap / (heatmap.sum() + 1e-8)
        return heatmap, {
            "attention_reason": "ok",
            "adapter": "qwen3_vl_hf",
            "model_class": getattr(self, "model_class_name", "unknown"),
            "n_image_tokens": n_tokens,
            "grid_h": int(gh),
            "grid_w": int(gw),
            "localized_counterfactual_layers": [int(x) for x in layers],
            "attention_query": "candidate_appended_last_token",
            **grid_info,
        }

