from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Dict, Optional

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

try:
    from .base import AdapterOutput
except Exception:
    from base import AdapterOutput


class LLaVAHFAdapter:
    """Hugging Face LLaVA adapter for the model-agnostic CaL-VCD core.

    Supports checkpoints such as ``llava-hf/llava-1.5-7b-hf``
    """

    def __init__(self, model_id: str = "llava-hf/llava-1.5-7b-hf", device_map: str = "auto", torch_dtype: Optional[str] = "float16", trust_remote_code: bool = False):
        self.model_id = model_id
        self.device_map = device_map
        self.torch_dtype_name = torch_dtype
        self.trust_remote_code = trust_remote_code
        self.processor = None
        self.model = None
        self.model_input_device = None
        self.loaded_with_eager_attention = False
        self.lm_head = None
        self.language_norm = None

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

    def load(self, require_attentions: bool = False) -> None:
        if self.model is not None:
            if require_attentions and not self.loaded_with_eager_attention:
                raise RuntimeError("Adapter already loaded without eager attention. Start a fresh process or call load(require_attentions=True) first.")
            return
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=self.trust_remote_code)
        kwargs: Dict[str, Any] = {"device_map": self.device_map, "trust_remote_code": self.trust_remote_code}
        dtype = self._dtype()
        if dtype != "auto":
            kwargs["torch_dtype"] = dtype
        if require_attentions:
            kwargs["attn_implementation"] = "eager"
        self.model = LlavaForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
        self.model.eval()
        self.loaded_with_eager_attention = bool(require_attentions)
        self.model_input_device = next(self.model.parameters()).device
        self.lm_head = self.get_lm_head()
        self.language_norm = self.get_language_norm()

    def build_prompt(self, user_prompt: str) -> str:
        text = str(user_prompt)
        if "<image>" in text or "USER:" in text or "ASSISTANT:" in text:
            return text
        return f"USER: <image>\n{text}\nASSISTANT:"

    def _prepare_inputs(self, image, text: str):
        self.load(require_attentions=False)
        if image.mode != "RGB":
            image = image.convert("RGB")
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        return {k: v.to(self.model_input_device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    @torch.no_grad()
    def _forward(self, image, text: str, *, hidden: bool = False, attentions: bool = False) -> AdapterOutput:
        self.load(require_attentions=attentions)
        inputs = self._prepare_inputs(image, text)
        outputs = self.model(**inputs, output_hidden_states=hidden, output_attentions=attentions, return_dict=True)
        if attentions and (outputs.attentions is None or len(outputs.attentions) == 0):
            raise RuntimeError("No attentions returned. Load with attn_implementation='eager'.")
        return AdapterOutput(logits=outputs.logits[:, -1, :], hidden_states=outputs.hidden_states if hidden else None, attentions=outputs.attentions if attentions else None, input_ids=inputs.get("input_ids"), inputs=inputs, raw_outputs=outputs)

    def forward_logits(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=False, attentions=False)

    def forward_logits_hidden(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=True, attentions=False)

    def forward_logits_attn(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=False, attentions=True)

    def _get_multimodal_projector(self) -> torch.nn.Module:
        """Return the projector that maps vision features into LM hidden size.

        Transformers has exposed this module at slightly different nesting
        levels across LLaVA versions, so probe both supported layouts.
        """
        candidates = [
            getattr(self.model, "multi_modal_projector", None),
            getattr(getattr(self.model, "model", None), "multi_modal_projector", None),
        ]
        for module in candidates:
            if isinstance(module, torch.nn.Module):
                return module
        raise RuntimeError(
            "Could not locate the LLaVA multimodal projector. "
            "Projected-visual null branches currently support Hugging Face "
            "LlavaForConditionalGeneration layouts only."
        )

    @staticmethod
    def _transform_projected_visual_features(output: Any, mode: str, seed: int) -> Any:
        """Transform projector output while preserving any container type."""
        if torch.is_tensor(output):
            features = output
            if features.ndim < 3:
                raise RuntimeError(
                    "Expected projected visual features with shape "
                    "[batch, visual_tokens, hidden], got "
                    f"{tuple(features.shape)}"
                )

            canonical = str(mode).strip().lower()
            if canonical in {
                "zero_visual_embeddings",
                "zeroed_visual_embeddings",
                "zero_embeddings",
            }:
                return torch.zeros_like(features)

            if canonical in {
                "shuffle_visual_tokens",
                "shuffled_visual_tokens",
                "shuffle_tokens",
            }:
                num_tokens = int(features.shape[-2])
                if num_tokens <= 1:
                    return features
                # Construct the permutation on CPU for compatibility across CUDA
                # and accelerator backends, then move the indices to the feature device.
                generator = torch.Generator(device="cpu")
                generator.manual_seed(int(seed))
                permutation = torch.randperm(
                    num_tokens, generator=generator, device="cpu"
                ).to(features.device)
                return features.index_select(-2, permutation)

            raise ValueError(f"Unknown projected visual null mode: {mode}")

        if isinstance(output, tuple):
            if not output:
                return output
            return (
                LLaVAHFAdapter._transform_projected_visual_features(
                    output[0], mode, seed
                ),
                *output[1:],
            )

        if isinstance(output, list):
            if not output:
                return output
            return [
                LLaVAHFAdapter._transform_projected_visual_features(
                    output[0], mode, seed
                ),
                *output[1:],
            ]

        raise RuntimeError(
            "Unsupported multimodal-projector output type: "
            f"{type(output).__name__}"
        )

    @contextmanager
    def _projected_visual_transform(self, mode: str, seed: int):
        projector = self._get_multimodal_projector()

        def hook(_module, _inputs, output):
            return self._transform_projected_visual_features(output, mode, seed)

        handle = projector.register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    @torch.no_grad()
    def forward_logits_visual_null(
        self, image, text: str, mode: str, seed: int = 0
    ) -> AdapterOutput:
        """Forward with projected visual embeddings zeroed or token-shuffled.

        This keeps normal image preprocessing and vision encoding intact, then
        modifies the projector output immediately before it is merged into the
        language-model input sequence. It is therefore distinct from gray, black,
        noise, blur, and other pixel-space null images.
        """
        self.load(require_attentions=False)
        inputs = self._prepare_inputs(image, text)
        with self._projected_visual_transform(mode=mode, seed=int(seed)):
            outputs = self.model(
                **inputs,
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True,
            )
        return AdapterOutput(
            logits=outputs.logits[:, -1, :],
            hidden_states=None,
            attentions=None,
            input_ids=inputs.get("input_ids"),
            inputs=inputs,
            raw_outputs=outputs,
        )

    def decode_token(self, token_id: int) -> str:
        self.load(require_attentions=False)
        return self.processor.tokenizer.decode([int(token_id)])

    def decode_ids(self, token_ids: list[int]) -> str:
        self.load(require_attentions=False)
        return self.processor.tokenizer.decode([int(x) for x in token_ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def eos_token_id(self) -> Optional[int]:
        self.load(require_attentions=False)
        return self.processor.tokenizer.eos_token_id

    def get_lm_head(self):
        if hasattr(self.model, "get_output_embeddings"):
            lm_head = self.model.get_output_embeddings()
            if lm_head is not None:
                return lm_head
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head
        if hasattr(self.model, "model") and hasattr(self.model.model, "lm_head"):
            return self.model.model.lm_head
        raise AttributeError("Could not find LM head.")

    def get_language_norm(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            lm = self.model.model.language_model
            if hasattr(lm, "norm"):
                return lm.norm
            if hasattr(lm, "model") and hasattr(lm.model, "norm"):
                return lm.model.norm
        if hasattr(self.model, "language_model"):
            lm = self.model.language_model
            if hasattr(lm, "norm"):
                return lm.norm
            if hasattr(lm, "model") and hasattr(lm.model, "norm"):
                return lm.model.norm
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

    def _image_token_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        image_token_id = getattr(self.model.config, "image_token_index", None)
        if image_token_id is None:
            raise RuntimeError("Could not find model.config.image_token_index")
        positions = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            raise RuntimeError("No image token positions found in input_ids")
        return positions

    def _image_attention_vector_for_layer(self, output: AdapterOutput, layer_idx: int):
        if output.attentions is None or output.input_ids is None:
            return None
        try:
            positions = self._image_token_positions(output.input_ids)
            attn = output.attentions[layer_idx][0]  # [heads, query_len, key_len]
        except (RuntimeError, IndexError):
            return None
        query_len = attn.shape[-2]
        key_len = attn.shape[-1]
        valid_positions = positions[positions < key_len]
        if valid_positions.numel() == 0:
            return None
        q = torch.tensor([query_len - 1], dtype=torch.long, device=attn.device)
        valid_positions = valid_positions.to(attn.device)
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
            return None, {"attention_reason": "no_layer_maps"}
        stacked = torch.stack(layer_maps, dim=0)
        patch_attn = stacked.max(dim=0).values if str(cfg.localized_counterfactual_layer_aggregation) == "max" else stacked.mean(dim=0)
        n_patches = patch_attn.numel()
        grid = int(math.sqrt(n_patches))
        if grid * grid != n_patches:
            return None, {"attention_reason": "non_square_image_token_grid", "n_patches": int(n_patches)}
        heatmap = patch_attn.reshape(grid, grid).numpy()
        heatmap = heatmap / (heatmap.sum() + 1e-8)
        return heatmap, {"attention_reason": "ok", "adapter": "llava_hf", "n_patches": int(n_patches), "grid": int(grid), "localized_counterfactual_layers": [int(x) for x in layers], "attention_query": "candidate_appended_last_token"}

