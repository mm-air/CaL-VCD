from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .base import AdapterOutput


class InstructBLIPHFAdapter:
    """HF InstructBLIP adapter for the CaL-VCD core.

    Target checkpoint family:
      - Salesforce/instructblip-vicuna-7b
      - Salesforce/instructblip-vicuna-13b

    This adapter targets the decoder-only Vicuna/LLaMA InstructBLIP models first.
    It supports the same CaL-VCD adapter API as the LLaVA-HF adapter:
      forward logits, hidden states, attentions, token decoding, hidden->logits,
      and candidate-specific visual attention maps.

    Localized visual evidence for InstructBLIP is estimated as:
      LM candidate-token attention to Q-Former query tokens
      x Q-Former cross-attention from query tokens to ViT image patches.
    """

    def __init__(
        self,
        model_id: str = "Salesforce/instructblip-vicuna-7b",
        device_map: str = "auto",
        torch_dtype: Optional[str] = "float16",
        trust_remote_code: bool = False,
    ):
        self.model_id = model_id
        self.device_map = device_map
        self.torch_dtype_name = torch_dtype
        self.trust_remote_code = trust_remote_code

        self.processor = None
        self.model = None
        self.model_input_device = None
        self.loaded_with_attentions = False
        self.lm_head = None
        self.language_norm = None

        # Lazy imports, populated in load().
        self._processor_cls = None
        self._model_cls = None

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

    def _ensure_imports(self):
        if self._processor_cls is not None and self._model_cls is not None:
            return
        try:
            from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor
        except Exception as exc:
            raise ImportError(
                "Could not import HF InstructBLIP classes. You likely need a transformers "
                "version that provides InstructBlipProcessor and "
                "InstructBlipForConditionalGeneration. Original error: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self._processor_cls = InstructBlipProcessor
        self._model_cls = InstructBlipForConditionalGeneration

    def _set_attention_flags(self, enabled: bool) -> None:
        if self.model is None:
            return
        # Be permissive: different transformers versions place these configs in
        # slightly different places.
        for obj in [
            getattr(self.model, "config", None),
            getattr(getattr(self.model, "language_model", None), "config", None),
            getattr(getattr(self.model, "qformer", None), "config", None),
            getattr(getattr(self.model, "vision_model", None), "config", None),
        ]:
            if obj is not None:
                try:
                    obj.output_attentions = bool(enabled)
                except Exception:
                    pass

    def load(self, require_attentions: bool = False) -> None:
        if self.model is not None:
            if require_attentions and not self.loaded_with_attentions:
                raise RuntimeError(
                    "Adapter already loaded without attentions. Start a fresh process "
                    "or call load(require_attentions=True) first."
                )
            return

        self._ensure_imports()
        self.processor = self._processor_cls.from_pretrained(
            self.model_id,
            trust_remote_code=self.trust_remote_code,
        )

        kwargs: Dict[str, Any] = {
            "device_map": self.device_map,
            "trust_remote_code": self.trust_remote_code,
        }
        dtype = self._dtype()
        if dtype != "auto":
            kwargs["torch_dtype"] = dtype
        if require_attentions:
            # Needed for modern sdpa/flash attention implementations that do not
            # reliably return attention tensors. Older transformers may ignore or
            # reject this, so fall back below.
            kwargs["attn_implementation"] = "eager"

        try:
            self.model = self._model_cls.from_pretrained(self.model_id, **kwargs)
        except TypeError:
            kwargs.pop("attn_implementation", None)
            self.model = self._model_cls.from_pretrained(self.model_id, **kwargs)

        self.model.eval()

        if not bool(getattr(self.model.config, "use_decoder_only_language_model", False)):
            raise NotImplementedError(
                "This adapter currently supports decoder-only InstructBLIP checkpoints "
                "such as Salesforce/instructblip-vicuna-7b and -13b."
            )

        num_query_tokens = int(getattr(self.model.config, "num_query_tokens", 0) or 0)
        if num_query_tokens > 0 and getattr(self.processor, "num_query_tokens", None) != num_query_tokens:
            self.processor.num_query_tokens = num_query_tokens

        self.loaded_with_attentions = bool(require_attentions)
        self._set_attention_flags(require_attentions)
        self.model_input_device = next(self.model.parameters()).device
        self.lm_head = self.get_lm_head()
        self.language_norm = self.get_language_norm()

    # ------------------------------------------------------------------
    # Prompt / input prep
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_instructblip_prompt(user_prompt: str) -> str:
        """Convert the shared prompt while preserving generated assistant text."""
        text = str(user_prompt).strip()
        assistant_suffix = ""

        for marker in ("ASSISTANT:", "Assistant:", "###Assistant:"):
            if marker in text:
                text, assistant_suffix = text.split(marker, 1)
                break

        for marker in ("USER:", "User:", "###Human:"):
            if marker in text:
                text = text.split(marker, 1)[-1]
                break

        # The image is supplied through pixel_values; a literal image marker is
        # not part of the natural-language instruction.
        question = text.replace("<image>", "").strip()
        if not assistant_suffix:
            return question
        return f"{question}\n{assistant_suffix}"

    def build_prompt(self, user_prompt: str) -> str:
        return self._clean_instructblip_prompt(user_prompt)

    def _prepare_inputs(self, image, text: str):
        self.load(require_attentions=False)
        if image.mode != "RGB":
            image = image.convert("RGB")
        text = self._clean_instructblip_prompt(text)
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        out = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                out[k] = v.to(self.model_input_device)
            else:
                out[k] = v
        return out

    # ------------------------------------------------------------------
    # Forward methods
    # ------------------------------------------------------------------

    @staticmethod
    def _get_attr(obj: Any, name: str, default=None):
        if obj is None:
            return default
        if hasattr(obj, name):
            return getattr(obj, name)
        if isinstance(obj, dict):
            return obj.get(name, default)
        return default

    def _extract_language_outputs(self, outputs: Any):
        return (
            self._get_attr(outputs, "language_model_outputs")
            or self._get_attr(outputs, "language_outputs")
            or self._get_attr(outputs, "lm_outputs")
        )

    def _extract_hidden_states(self, outputs: Any):
        lm_out = self._extract_language_outputs(outputs)
        hs = self._get_attr(lm_out, "hidden_states")
        if hs is not None:
            return hs
        return self._get_attr(outputs, "hidden_states")

    def _extract_lm_attentions(self, outputs: Any):
        lm_out = self._extract_language_outputs(outputs)
        attn = self._get_attr(lm_out, "attentions")
        if attn is not None:
            return attn
        return self._get_attr(outputs, "attentions")

    def _extract_qformer_outputs(self, outputs: Any):
        return (
            self._get_attr(outputs, "qformer_outputs")
            or self._get_attr(outputs, "qformer_output")
        )

    def _extract_qformer_cross_attentions(self, outputs: Any):
        qout = self._extract_qformer_outputs(outputs)
        cross = self._get_attr(qout, "cross_attentions")
        if cross is not None:
            return cross
        # Some versions expose all attentions only. These are less reliable for
        # patch maps, so use only as a last resort when shaped like cross-attn.
        return self._get_attr(qout, "attentions")

    @torch.no_grad()
    def _forward(self, image, text: str, *, hidden: bool = False, attentions: bool = False) -> AdapterOutput:
        self.load(require_attentions=attentions)
        inputs = self._prepare_inputs(image, text)

        kwargs = dict(inputs)
        kwargs.update(
            output_hidden_states=bool(hidden),
            output_attentions=bool(attentions),
            return_dict=True,
        )
        # Avoid cache because the CaL-VCD core re-feeds full text every step and
        # cache sometimes suppresses full attentions/hidden states.
        kwargs_with_cache = dict(kwargs)
        kwargs_with_cache["use_cache"] = False

        try:
            outputs = self.model(**kwargs_with_cache)
        except TypeError:
            outputs = self.model(**kwargs)

        logits = self._get_attr(outputs, "logits")
        if logits is None:
            lm_out = self._extract_language_outputs(outputs)
            logits = self._get_attr(lm_out, "logits")
        if logits is None:
            raise RuntimeError("InstructBLIP forward did not return logits.")

        hidden_states = self._extract_hidden_states(outputs) if hidden else None
        lm_attentions = self._extract_lm_attentions(outputs) if attentions else None
        qformer_cross = self._extract_qformer_cross_attentions(outputs) if attentions else None

        if attentions and (lm_attentions is None or len(lm_attentions) == 0):
            raise RuntimeError("No language-model attentions returned for InstructBLIP.")

        return AdapterOutput(
            logits=logits[:, -1, :],
            hidden_states=hidden_states,
            attentions=lm_attentions,
            input_ids=inputs.get("input_ids"),
            inputs=inputs,
            raw_outputs={
                "outputs": outputs,
                "lm_attentions": lm_attentions,
                "qformer_cross_attentions": qformer_cross,
            },
        )

    def forward_logits(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=False, attentions=False)

    def forward_logits_hidden(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=True, attentions=False)

    def forward_logits_attn(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=False, attentions=True)

    # ------------------------------------------------------------------
    # Tokenizer / LM head helpers
    # ------------------------------------------------------------------

    @property
    def tokenizer(self):
        self.load(require_attentions=False)
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None:
            raise AttributeError("InstructBLIP processor has no language tokenizer.")
        return tok

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode([int(token_id)])

    def decode_ids(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            [int(x) for x in token_ids],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def eos_token_id(self) -> Optional[int]:
        return self.tokenizer.eos_token_id

    def get_lm_head(self):
        if hasattr(self.model, "get_output_embeddings"):
            lm_head = self.model.get_output_embeddings()
            if lm_head is not None:
                return lm_head
        lm = getattr(self.model, "language_model", None)
        if lm is not None:
            if hasattr(lm, "get_output_embeddings"):
                lm_head = lm.get_output_embeddings()
                if lm_head is not None:
                    return lm_head
            for name in ["lm_head", "embed_out"]:
                if hasattr(lm, name):
                    return getattr(lm, name)
        for name in ["lm_head", "language_model_head"]:
            if hasattr(self.model, name):
                return getattr(self.model, name)
        raise AttributeError("Could not find InstructBLIP language-model head.")

    def get_language_norm(self):
        lm = getattr(self.model, "language_model", None)
        candidates = []
        if lm is not None:
            candidates.extend([
                lm,
                getattr(lm, "model", None),
                getattr(getattr(lm, "model", None), "model", None),
                getattr(lm, "base_model", None),
            ])
        candidates.extend([
            getattr(self.model, "model", None),
            getattr(getattr(self.model, "model", None), "language_model", None),
        ])
        for obj in candidates:
            if obj is None:
                continue
            for name in ["norm", "final_layer_norm", "ln_f"]:
                if hasattr(obj, name):
                    return getattr(obj, name)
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
    # InstructBLIP visual attention map
    # ------------------------------------------------------------------

    def _num_query_tokens(self) -> int:
        for obj in [
            getattr(self.model, "config", None),
            getattr(getattr(self.model, "config", None), "qformer_config", None),
            getattr(getattr(self.model, "qformer", None), "config", None),
        ]:
            if obj is None:
                continue
            for name in ["num_query_tokens", "query_length"]:
                v = getattr(obj, name, None)
                if v is not None:
                    return int(v)
        qt = getattr(self.model, "query_tokens", None)
        if torch.is_tensor(qt):
            return int(qt.shape[1])
        # InstructBLIP default is normally 32 query tokens.
        return 32

    def _normalise_layers(self, layers: Sequence[int] | str, n: int) -> List[int]:
        if isinstance(layers, str):
            raw = [int(x.strip()) for x in layers.split(",") if x.strip()]
        else:
            raw = [int(x) for x in layers]
        out = []
        for idx in raw:
            j = idx if idx >= 0 else n + idx
            if 0 <= j < n:
                out.append(j)
        return out

    def _lm_query_attention(self, output: AdapterOutput, cfg: Any) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        lm_attns = output.attentions
        if lm_attns is None or len(lm_attns) == 0:
            return None, {"lm_attention_reason": "no_lm_attentions"}
        nq = self._num_query_tokens()
        layers = self._normalise_layers(cfg.localized_counterfactual_attention_layers, len(lm_attns))
        if not layers:
            return None, {"lm_attention_reason": "no_valid_lm_layers", "n_lm_layers": len(lm_attns)}

        layer_vecs = []
        skipped = []
        for layer_idx in layers:
            try:
                attn = lm_attns[layer_idx][0]  # [heads, query_len, key_len]
                key_len = int(attn.shape[-1])
                query_len = int(attn.shape[-2])
                q_end = min(nq, key_len)
                if q_end <= 0:
                    skipped.append((layer_idx, "no_query_keys"))
                    continue
                last_q = query_len - 1
                vec = attn[:, last_q, :q_end].mean(dim=0).detach().float().cpu()
                if vec.numel() < nq:
                    pad = torch.zeros(nq - vec.numel(), dtype=vec.dtype)
                    vec = torch.cat([vec, pad], dim=0)
                else:
                    vec = vec[:nq]
                layer_vecs.append(vec / (vec.sum() + 1e-8))
            except Exception as exc:
                skipped.append((layer_idx, f"{type(exc).__name__}:{exc}"))

        if not layer_vecs:
            return None, {"lm_attention_reason": "no_valid_lm_layer_vectors", "skipped": skipped}

        stacked = torch.stack(layer_vecs, dim=0)
        if str(getattr(cfg, "localized_counterfactual_layer_aggregation", "mean")) == "max":
            out = stacked.max(dim=0).values
        else:
            out = stacked.mean(dim=0)
        return out / (out.sum() + 1e-8), {
            "lm_attention_reason": "ok",
            "lm_layers": layers,
            "num_query_tokens": nq,
            "skipped_lm_layers": skipped,
        }

    def _qformer_query_patch_attention(self, output: AdapterOutput) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        raw = output.raw_outputs or {}
        cross = raw.get("qformer_cross_attentions") if isinstance(raw, dict) else None
        if cross is None or len(cross) == 0:
            return None, {"qformer_attention_reason": "no_qformer_cross_attentions"}

        nq = self._num_query_tokens()
        maps = []
        skipped = []
        for li, attn in enumerate(cross):
            try:
                if attn is None:
                    continue
                # Expected cross-attn shape: [batch, heads, q_len, vision_key_len].
                a = attn[0].detach().float().cpu()
                if a.ndim != 3:
                    skipped.append((li, f"bad_ndim_{a.ndim}"))
                    continue
                q_len = int(a.shape[-2])
                key_len = int(a.shape[-1])
                q_end = min(nq, q_len)
                if q_end <= 0 or key_len <= 1:
                    skipped.append((li, f"bad_shape_q{q_len}_k{key_len}"))
                    continue
                # Average heads -> [q, vision_seq]. Keep query-token rows only.
                q_patch = a.mean(dim=0)[:q_end, :]
                # Most ViT outputs include a CLS token at index 0. Drop it if the
                # remaining length is square. Otherwise keep all keys if square.
                if q_patch.shape[-1] > 1:
                    no_cls = q_patch[:, 1:]
                    g = int(math.sqrt(no_cls.shape[-1]))
                    if g * g == no_cls.shape[-1]:
                        q_patch = no_cls
                    else:
                        g_all = int(math.sqrt(q_patch.shape[-1]))
                        if g_all * g_all != q_patch.shape[-1]:
                            skipped.append((li, f"non_square_keys_{q_patch.shape[-1]}"))
                            continue
                # Pad missing query rows if q_len < nq.
                if q_patch.shape[0] < nq:
                    pad = torch.zeros(nq - q_patch.shape[0], q_patch.shape[1], dtype=q_patch.dtype)
                    q_patch = torch.cat([q_patch, pad], dim=0)
                else:
                    q_patch = q_patch[:nq]
                q_patch = q_patch / (q_patch.sum(dim=-1, keepdim=True) + 1e-8)
                maps.append(q_patch)
            except Exception as exc:
                skipped.append((li, f"{type(exc).__name__}:{exc}"))

        if not maps:
            return None, {"qformer_attention_reason": "no_valid_qformer_maps", "skipped_qformer_layers": skipped}

        q_to_patch = torch.stack(maps, dim=0).mean(dim=0)  # [nq, n_patches]
        return q_to_patch, {
            "qformer_attention_reason": "ok",
            "qformer_cross_layers_used": len(maps),
            "skipped_qformer_layers": skipped,
            "num_query_tokens": nq,
            "n_patches": int(q_to_patch.shape[-1]),
        }

    def visual_attention_map(self, output: AdapterOutput, candidate_token_id: int, text: str, cfg: Any):
        lm_q, lm_info = self._lm_query_attention(output, cfg)
        q_patch, q_info = self._qformer_query_patch_attention(output)

        if lm_q is None or q_patch is None:
            info = {
                "attention_reason": "missing_lm_or_qformer_attention",
                "adapter": "instructblip_hf",
                **lm_info,
                **q_info,
            }
            return None, info

        nq = min(lm_q.numel(), q_patch.shape[0])
        lm_q = lm_q[:nq]
        q_patch = q_patch[:nq, :]
        patch_attn = torch.matmul(lm_q, q_patch)  # [n_patches]
        patch_attn = patch_attn.detach().float().cpu()
        patch_attn = patch_attn / (patch_attn.sum() + 1e-8)

        n_patches = int(patch_attn.numel())
        grid = int(math.sqrt(n_patches))
        if grid * grid != n_patches:
            return None, {
                "attention_reason": "non_square_qformer_patch_grid",
                "adapter": "instructblip_hf",
                "n_patches": n_patches,
                **lm_info,
                **q_info,
            }

        heatmap = patch_attn.reshape(grid, grid).numpy()
        heatmap = heatmap / (heatmap.sum() + 1e-8)
        return heatmap, {
            "attention_reason": "ok",
            "adapter": "instructblip_hf",
            "attention_query": "lm_candidate_last_token_to_qformer_queries_x_qformer_cross_attention",
            "candidate_token_id": int(candidate_token_id),
            "n_patches": n_patches,
            "grid": grid,
            **lm_info,
            **q_info,
        }

