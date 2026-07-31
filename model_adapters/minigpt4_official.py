from __future__ import annotations

import contextlib
import importlib
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .base import AdapterOutput


class MiniGPT4Adapter:
    """MiniGPT-4 adapter for the CaL-VCD core.

    This adapter targets the official MiniGPT-4 repository layout and loads the
    registered model and visual processor from its evaluation configuration.

    It exposes the same API as the LLaVA-HF adapter, but builds MiniGPT-4
    inputs_embeds directly using the visual encoder, Q-Former query tokens, and
    Vicuna/LLaMA language model.

    Localized visual evidence is estimated as:

        LM candidate-token attention to MiniGPT-4 image query embeddings
        x Q-Former cross-attention from query tokens to ViT image patches
        -> candidate-specific patch heatmap

    If Q-Former cross-attentions are not available in a local MiniGPT-4 fork,
    visual_attention_map() returns None and the CaL-VCD core falls back to the
    configured global perturbation path.
    """

    DEFAULT_TEMPLATE = "###Human: <Img><ImageHere></Img> {question} ###Assistant:"

    def __init__(
        self,
        model_id: str = "minigpt4",
        minigpt4_repo_path: Optional[str] = None,
        cfg_path: Optional[str] = None,
        device: Optional[str] = None,
        torch_dtype: Optional[str] = "float16",
        trust_remote_code: bool = False,
        prompt_template: Optional[str] = None,
    ):
        self.model_id = model_id
        self.minigpt4_repo_path = minigpt4_repo_path or os.environ.get("MINIGPT4_REPO_PATH")
        self.cfg_path = cfg_path or os.environ.get("MINIGPT4_CFG_PATH")
        self.device_name = device or os.environ.get("MINIGPT4_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype_name = torch_dtype
        self.trust_remote_code = trust_remote_code
        self.prompt_template = prompt_template or self.DEFAULT_TEMPLATE

        self.model = None
        self.vis_processor = None
        self.tokenizer = None
        self.llama_model = None
        self.model_input_device = None
        self.loaded_with_attentions = False
        self.lm_head = None
        self.language_norm = None
        self._Config = None
        self._registry = None

    # ------------------------------------------------------------------
    # Loading / dtype helpers
    # ------------------------------------------------------------------

    def _dtype(self):
        if self.torch_dtype_name in {None, "auto"}:
            return None
        key = str(self.torch_dtype_name).lower()
        if key in {"float16", "fp16", "half"}:
            return torch.float16
        if key in {"bfloat16", "bf16"}:
            return torch.bfloat16
        if key in {"float32", "fp32"}:
            return torch.float32
        raise ValueError(f"Unknown torch_dtype={self.torch_dtype_name}")

    def _resolve_repo_path(self) -> Optional[Path]:
        if self.minigpt4_repo_path:
            p = Path(self.minigpt4_repo_path).expanduser().resolve()
            return p
        # Conservative local guesses, used only if the user did not pass a path.
        for cand in [
            Path.cwd() / "external/main_table_methods/halc",
            Path.cwd() / "external/main_table_methods/vista",
            Path.cwd() / "external/main_table_methods/pai",
            Path.cwd() / "external/repos/MiniGPT-4",
            Path.cwd(),
        ]:
            if (cand / "minigpt4").exists():
                return cand.resolve()
        return None

    def _resolve_cfg_path(self, repo_path: Optional[Path]) -> Path:
        if self.cfg_path:
            return Path(self.cfg_path).expanduser().resolve()
        if repo_path is None:
            return Path("eval_configs/minigpt4_eval.yaml").resolve()

        candidates = [
            repo_path / "eval_configs" / "minigpt4_eval.yaml",
            repo_path / "minigpt4" / "eval_config" / "minigpt4_eval.yaml",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return candidates[0].resolve()

    def _patch_transformers_compat(self) -> None:
        """Compatibility shim for old MiniGPT-4 / BLIP2 code on newer transformers."""
        try:
            import torch
            import torch.nn as nn
            import transformers.modeling_utils as modeling_utils
            try:
                from transformers.modeling_utils import PreTrainedModel

                def _get_all_tied_weights_keys(self):
                    val = getattr(self, "_compat_all_tied_weights_keys", None)
                    if val is not None:
                        return val
                    val = getattr(self, "_tied_weights_keys", None)
                    if isinstance(val, dict):
                        return val
                    return {}

                def _set_all_tied_weights_keys(self, value):
                    self.__dict__["_compat_all_tied_weights_keys"] = value

                PreTrainedModel.all_tied_weights_keys = property(
                    _get_all_tied_weights_keys,
                    _set_all_tied_weights_keys,
                )
            except Exception:
                pass


            try:
                import transformers.pytorch_utils as pytorch_utils
            except Exception:
                pytorch_utils = None

            def _fallback_apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
                if chunk_size and chunk_size > 0:
                    tensor_shape = input_tensors[0].shape[chunk_dim]
                    if tensor_shape % chunk_size != 0:
                        raise ValueError("The dimension to be chunked must be a multiple of chunk_size")
                    num_chunks = tensor_shape // chunk_size
                    input_chunks = tuple(t.chunk(num_chunks, dim=chunk_dim) for t in input_tensors)
                    output_chunks = tuple(forward_fn(*chunk) for chunk in zip(*input_chunks))
                    return torch.cat(output_chunks, dim=chunk_dim)
                return forward_fn(*input_tensors)

            def _fallback_find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
                mask = torch.ones(n_heads, head_size)
                heads = set(heads) - set(already_pruned_heads)
                for head in heads:
                    head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                    mask[head] = 0
                mask = mask.view(-1).contiguous().eq(1)
                index = torch.arange(len(mask))[mask].long()
                return heads, index

            def _fallback_prune_linear_layer(layer, index, dim=0):
                index = index.to(layer.weight.device)
                W = layer.weight.index_select(dim, index).clone().detach()
                if layer.bias is not None:
                    if dim == 1:
                        b = layer.bias.clone().detach()
                    else:
                        b = layer.bias[index].clone().detach()
                new_size = list(layer.weight.size())
                new_size[dim] = len(index)
                new_layer = nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(layer.weight.device)
                new_layer.weight.requires_grad = False
                new_layer.weight.copy_(W.contiguous())
                new_layer.weight.requires_grad = True
                if layer.bias is not None:
                    new_layer.bias.requires_grad = False
                    new_layer.bias.copy_(b.contiguous())
                    new_layer.bias.requires_grad = True
                return new_layer

            def _compat_get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
                if head_mask is None:
                    return [None] * num_hidden_layers

                import torch
                if head_mask.dim() == 1:
                    head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
                elif head_mask.dim() == 2:
                    head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)

                if is_attention_chunked:
                    head_mask = head_mask.unsqueeze(-1)

                dtype = getattr(self, "dtype", None)
                if dtype is None:
                    try:
                        dtype = next(self.parameters()).dtype
                    except Exception:
                        dtype = torch.float32
                return head_mask.to(dtype=dtype)

            try:
                from transformers.modeling_utils import PreTrainedModel
                if not hasattr(PreTrainedModel, "get_head_mask"):
                    PreTrainedModel.get_head_mask = _compat_get_head_mask
            except Exception:
                pass

            compat = {
                "apply_chunking_to_forward": _fallback_apply_chunking_to_forward,
                "find_pruneable_heads_and_indices": _fallback_find_pruneable_heads_and_indices,
                "prune_linear_layer": _fallback_prune_linear_layer,
            }

            for name, fallback in compat.items():
                if not hasattr(modeling_utils, name):
                    if pytorch_utils is not None and hasattr(pytorch_utils, name):
                        setattr(modeling_utils, name, getattr(pytorch_utils, name))
                    else:
                        setattr(modeling_utils, name, fallback)

        except Exception:
            pass

    def _ensure_imports(self) -> None:
        self._patch_transformers_compat()
        if self._Config is not None and self._registry is not None:
            return

        repo_path = self._resolve_repo_path()
        if repo_path is not None and str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        try:
            # Import registration modules before consulting the registry.
            for module_name in (
                "minigpt4.datasets.builders",
                "minigpt4.models",
                "minigpt4.processors",
                "minigpt4.runners",
                "minigpt4.tasks",
            ):
                importlib.import_module(module_name)
            from minigpt4.common.config import Config  # type: ignore
            from minigpt4.common.registry import registry  # type: ignore
        except Exception as exc:
            raise ImportError(
                "Could not import MiniGPT-4. Set --minigpt4_repo_path or "
                "MINIGPT4_REPO_PATH to the repository root containing the "
                "minigpt4 package. Original error: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        self._Config = Config
        self._registry = registry

    def _load_official_model(self, cfg_path: Path):
        args = SimpleNamespace(cfg_path=str(cfg_path), options=None)
        cfg = self._Config(args)
        model_config = cfg.model_cfg

        if str(self.device_name).startswith("cuda"):
            device_index = 0
            if ":" in str(self.device_name):
                device_index = int(str(self.device_name).split(":", 1)[1])
            model_config.device_8bit = device_index

        model_cls = self._registry.get_model_class(model_config.arch)
        if model_cls is None:
            raise RuntimeError(f"MiniGPT-4 model architecture is not registered: {model_config.arch}")
        model = model_cls.from_config(model_config)

        dataset_keys = list(cfg.datasets_cfg.keys())
        if not dataset_keys:
            raise RuntimeError("MiniGPT-4 config contains no dataset processor configuration.")
        processor_cfg = cfg.datasets_cfg.get(dataset_keys[0]).vis_processor.train
        processor_cls = self._registry.get_processor_class(processor_cfg.name)
        if processor_cls is None:
            raise RuntimeError(f"MiniGPT-4 visual processor is not registered: {processor_cfg.name}")
        vis_processor = processor_cls.from_config(processor_cfg)
        return model, vis_processor

    def _set_attention_flags(self, enabled: bool) -> None:
        for obj in [
            getattr(getattr(self.model, "Qformer", None), "config", None),
            getattr(getattr(self.model, "qformer", None), "config", None),
            getattr(getattr(self.llama_model, "config", None), "config", None),
            getattr(self.llama_model, "config", None),
        ]:
            if obj is not None:
                with contextlib.suppress(Exception):
                    obj.output_attentions = bool(enabled)

    def load(self, require_attentions: bool = False) -> None:
        if self.model is not None:
            if require_attentions and not self.loaded_with_attentions:
                # MiniGPT-4 can usually toggle attentions at call time, so allow
                # upgrading in-place rather than forcing a fresh process.
                self.loaded_with_attentions = True
                self._set_attention_flags(True)
            return

        self._ensure_imports()
        repo_path = self._resolve_repo_path()
        cfg_path = self._resolve_cfg_path(repo_path)
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"MiniGPT-4 cfg not found: {cfg_path}. Pass --minigpt4_cfg_path."
            )

        model, vis_processor = self._load_official_model(cfg_path)
        self.model = model
        self.vis_processor = vis_processor
        self.model.eval()

        self.device = torch.device(self.device_name)
        # Some forks already place modules on CUDA or use device maps. Move only
        # when the module supports it and ignore harmless failures.
        with contextlib.suppress(Exception):
            self.model.to(self.device)

        self.tokenizer = getattr(self.model, "llama_tokenizer", None)
        self.llama_model = getattr(self.model, "llama_model", None)
        if self.tokenizer is None or self.llama_model is None:
            raise AttributeError(
                "MiniGPT-4 model must expose llama_tokenizer and llama_model."
            )
        self.llama_model.eval()
        self.model_input_device = next(self.llama_model.parameters()).device
        self.loaded_with_attentions = bool(require_attentions)
        self._set_attention_flags(require_attentions)
        self.lm_head = self.get_lm_head()
        self.language_norm = self.get_language_norm()

    # ------------------------------------------------------------------
    # Prompt / image / input preparation
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_image_tags(text: str) -> str:
        for tok in ["<image>", "<ImageHere>", "<Img>", "</Img>"]:
            text = text.replace(tok, "")
        return text.strip()

    def _format_prompt(self, text: str) -> str:
        """Convert raw/LLaVA-style prompt+generated suffix to MiniGPT-4 format.

        Important: preserve generated suffix after ASSISTANT: so the universal
        core remains autoregressive when it re-feeds prompt + generated_ids.
        """
        text = str(text).strip()
        if "###Human:" in text and "###Assistant:" in text:
            return text

        suffix = ""
        body = text
        if "ASSISTANT:" in body:
            body, suffix = body.split("ASSISTANT:", 1)
        elif "Assistant:" in body and "###Assistant:" not in body:
            body, suffix = body.split("Assistant:", 1)

        if "USER:" in body:
            body = body.split("USER:", 1)[-1]
        if "###Human:" in body:
            body = body.split("###Human:", 1)[-1]

        question = self._strip_image_tags(body)
        prompt = self.prompt_template.format(question=question)
        return prompt + suffix

    def _ensure_imagehere_prompt(self, prompt: str) -> str:
        """MiniGPT-4 prompt_wrap requires exactly one <ImageHere> marker."""
        prompt = str(prompt).strip()
        if "<ImageHere>" in prompt:
            return prompt

        suffix = ""
        body = prompt
        for sep in ["###Assistant:", "ASSISTANT:", "Assistant:"]:
            if sep in body:
                body, suffix = body.split(sep, 1)
                break

        if "###Human:" in body:
            body = body.split("###Human:", 1)[-1]
        if "USER:" in body:
            body = body.split("USER:", 1)[-1]

        question = self._strip_image_tags(body).strip()

        template = getattr(self, "prompt_template", None)
        if not template or "<ImageHere>" not in str(template):
            template = "###Human: <Img><ImageHere></Img> {question} ###Assistant:"

        return template.format(question=question) + suffix

    def build_prompt(self, user_prompt: str) -> str:
        return self._format_prompt(user_prompt)

    def _preprocess_image(self, image) -> torch.Tensor:
        self.load(require_attentions=False)
        if image.mode != "RGB":
            image = image.convert("RGB")
        tensor = self.vis_processor(image)
        if not torch.is_tensor(tensor):
            tensor = torch.tensor(tensor, dtype=torch.float32)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        return tensor.to(self.model_input_device)

    def _maybe_autocast(self):
        if hasattr(self.model, "maybe_autocast"):
            try:
                return self.model.maybe_autocast()
            except Exception:
                pass
        dtype = self._dtype()
        if self.model_input_device is not None and self.model_input_device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}:
            return torch.cuda.amp.autocast(dtype=dtype)
        return contextlib.nullcontext()

    def _get_qformer(self):
        return getattr(self.model, "Qformer", None) or getattr(self.model, "qformer", None)

    def _encode_img_with_qformer_attention(self, image_tensor: torch.Tensor, need_attn: bool):
        """Return (img_embeds_for_llm, atts_img, qformer_cross_attentions)."""
        q_cross = None
        # Prefer explicit MiniGPT-4 internals so we can request cross-attentions.
        try:
            with self._maybe_autocast():
                visual_encoder = getattr(self.model, "visual_encoder")
                ln_vision = getattr(self.model, "ln_vision")
                qformer = self._get_qformer()
                query_tokens = getattr(self.model, "query_tokens")
                llama_proj = getattr(self.model, "llama_proj")

                image_embeds = ln_vision(visual_encoder(image_tensor)).to(self.model_input_device)
                image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device)
                query_tokens = query_tokens.expand(image_embeds.shape[0], -1, -1)

                bert = getattr(qformer, "bert", qformer)
                q_kwargs = dict(
                    query_embeds=query_tokens,
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_atts,
                    return_dict=True,
                )
                if need_attn:
                    q_kwargs["output_attentions"] = True
                try:
                    query_output = bert(**q_kwargs)
                except TypeError:
                    q_kwargs.pop("output_attentions", None)
                    query_output = bert(**q_kwargs)

                hidden = getattr(query_output, "last_hidden_state", None)
                if hidden is None and isinstance(query_output, (tuple, list)):
                    hidden = query_output[0]
                if hidden is None:
                    raise RuntimeError("Q-Former output has no last_hidden_state")
                img_embeds = llama_proj(hidden)
                atts_img = torch.ones(img_embeds.size()[:-1], dtype=torch.long, device=img_embeds.device)
                q_cross = getattr(query_output, "cross_attentions", None)
                if q_cross is None:
                    q_cross = getattr(query_output, "attentions", None)
                return img_embeds, atts_img, q_cross
        except Exception as exc:
            if need_attn:
                # Continue via encode_img, but record no cross-attention. The
                # visual map hook will report this and the core can fallback.
                self._last_qformer_attention_error = f"{type(exc).__name__}: {exc}"

        # Fallback to official encode_img path.
        with self._maybe_autocast():
            img_embeds, atts_img = self.model.encode_img(image_tensor)
        return img_embeds, atts_img, q_cross

    def _embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "embed_tokens"):
            return self.model.embed_tokens(ids)
        emb = self.llama_model.get_input_embeddings()
        return emb(ids)

    def _prepare_inputs(self, image, text: str, *, need_qformer_attn: bool = False) -> Dict[str, Any]:
        self.load(require_attentions=need_qformer_attn)
        image_tensor = self._preprocess_image(image)
        prompt = self._ensure_imagehere_prompt(self._format_prompt(text))

        img_embeds, atts_img, q_cross = self._encode_img_with_qformer_attention(image_tensor, need_qformer_attn)
        try:
            prompt_out = self.model.prompt_wrap(
                img_embeds=img_embeds,
                atts_img=atts_img,
                prompts=[prompt],
            )
        except TypeError:
            prompt_out = self.model.prompt_wrap(img_embeds, atts_img, [prompt])

        if isinstance(prompt_out, dict):
            def first_present(*names):
                for name in names:
                    value = prompt_out.get(name)
                    if value is not None:
                        return value
                return None

            inputs_embeds = first_present(
                "inputs_embeds", "embeds", "wrapped_img_embeds"
            )
            attention_mask = first_present(
                "attention_mask", "atts_img", "wrapped_atts_img"
            )
        elif isinstance(prompt_out, (tuple, list)):
            if len(prompt_out) < 2:
                raise RuntimeError(f"MiniGPT-4 prompt_wrap returned too few values: {len(prompt_out)}")
            inputs_embeds, attention_mask = prompt_out[0], prompt_out[1]
        else:
            raise RuntimeError(f"Unsupported MiniGPT-4 prompt_wrap return type: {type(prompt_out)}")

        if inputs_embeds is None or attention_mask is None:
            raise RuntimeError("Could not unpack MiniGPT-4 prompt_wrap output into inputs_embeds and attention_mask.")

        bs = inputs_embeds.shape[0]
        bos = torch.ones([bs, 1], dtype=torch.long, device=inputs_embeds.device) * int(self.tokenizer.bos_token_id)
        bos_embeds = self._embed_tokens(bos).to(inputs_embeds.device)
        atts_bos = torch.ones([bs, 1], dtype=attention_mask.dtype, device=attention_mask.device)

        # MiniGPT-4 prompt_wrap places image query embeddings at <ImageHere>.
        before = prompt.split("<ImageHere>", 1)[0]
        try:
            n_before = self.tokenizer(before, return_tensors="pt", add_special_tokens=False).input_ids.shape[-1]
        except Exception:
            n_before = 0
        img_start = int(n_before) + 1  # + BOS
        n_query = int(img_embeds.shape[1])
        img_end = img_start + n_query

        inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, attention_mask], dim=1)

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "_mini_prompt": prompt,
            "_mini_img_start_idx": img_start,
            "_mini_img_end_idx": img_end,
            "_mini_num_query_tokens": n_query,
            "_mini_qformer_cross_attentions": q_cross,
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    @staticmethod
    def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    @torch.no_grad()
    def _forward(self, image, text: str, *, hidden: bool = False, attentions: bool = False) -> AdapterOutput:
        self.load(require_attentions=attentions)
        inputs = self._prepare_inputs(image, text, need_qformer_attn=attentions)
        model_inputs = {
            "inputs_embeds": inputs["inputs_embeds"],
            "attention_mask": inputs["attention_mask"],
            "output_hidden_states": bool(hidden),
            "output_attentions": bool(attentions),
            "return_dict": True,
            "use_cache": False,
        }
        try:
            outputs = self.llama_model(**model_inputs)
        except TypeError:
            model_inputs.pop("use_cache", None)
            outputs = self.llama_model(**model_inputs)

        logits = self._get_attr(outputs, "logits")
        if logits is None:
            raise RuntimeError("MiniGPT-4 llama_model forward did not return logits.")
        hidden_states = self._get_attr(outputs, "hidden_states") if hidden else None
        lm_attentions = self._get_attr(outputs, "attentions") if attentions else None
        if attentions and (lm_attentions is None or len(lm_attentions) == 0):
            raise RuntimeError("No MiniGPT-4 language-model attentions returned.")

        return AdapterOutput(
            logits=logits[:, -1, :],
            hidden_states=hidden_states,
            attentions=lm_attentions,
            input_ids=None,
            inputs=inputs,
            raw_outputs={
                "outputs": outputs,
                "lm_attentions": lm_attentions,
                "qformer_cross_attentions": inputs.get("_mini_qformer_cross_attentions"),
                "qformer_attention_error": getattr(self, "_last_qformer_attention_error", None),
            },
        )

    def forward_logits(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=False, attentions=False)

    def forward_logits_hidden(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=True, attentions=False)

    def forward_logits_attn(self, image, text: str) -> AdapterOutput:
        return self._forward(image, text, hidden=False, attentions=True)

    # ------------------------------------------------------------------
    # Tokenizer / hidden->logits helpers
    # ------------------------------------------------------------------

    def decode_token(self, token_id: int) -> str:
        self.load(require_attentions=False)
        return self.tokenizer.decode([int(token_id)])

    def decode_ids(self, token_ids: list[int]) -> str:
        self.load(require_attentions=False)
        text = self.tokenizer.decode(
            [int(x) for x in token_ids],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return text

    def eos_token_id(self) -> Optional[int]:
        self.load(require_attentions=False)
        return self.tokenizer.eos_token_id

    def get_lm_head(self):
        if hasattr(self.llama_model, "get_output_embeddings"):
            lm_head = self.llama_model.get_output_embeddings()
            if lm_head is not None:
                return lm_head
        for name in ["lm_head", "embed_out"]:
            if hasattr(self.llama_model, name):
                return getattr(self.llama_model, name)
        raise AttributeError("Could not find MiniGPT-4 LM head.")

    def get_language_norm(self):
        candidates = [
            self.llama_model,
            getattr(self.llama_model, "model", None),
            getattr(getattr(self.llama_model, "model", None), "model", None),
            getattr(self.llama_model, "base_model", None),
        ]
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
    # Candidate-specific visual attention map
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_layers(layers: Sequence[int] | str, n: int) -> List[int]:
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
        if output.attentions is None or len(output.attentions) == 0 or output.inputs is None:
            return None, {"lm_attention_reason": "no_lm_attentions"}
        start = int(output.inputs.get("_mini_img_start_idx", 0))
        end = int(output.inputs.get("_mini_img_end_idx", 0))
        nq = int(output.inputs.get("_mini_num_query_tokens", max(0, end - start)))
        if end <= start or nq <= 0:
            return None, {"lm_attention_reason": "bad_image_span", "start": start, "end": end, "nq": nq}
        layers = self._normalise_layers(cfg.localized_counterfactual_attention_layers, len(output.attentions))
        if not layers:
            return None, {"lm_attention_reason": "no_valid_lm_layers", "n_lm_layers": len(output.attentions)}
        vecs = []
        skipped = []
        for layer_idx in layers:
            try:
                attn = output.attentions[layer_idx][0]  # [heads, q_len, k_len]
                q_len = int(attn.shape[-2])
                k_len = int(attn.shape[-1])
                s = min(start, k_len)
                e = min(end, k_len)
                if e <= s:
                    skipped.append((layer_idx, "span_out_of_range"))
                    continue
                last_q = q_len - 1
                v = attn[:, last_q, s:e].mean(dim=0).detach().float().cpu()
                if v.numel() < nq:
                    v = torch.cat([v, torch.zeros(nq - v.numel(), dtype=v.dtype)])
                elif v.numel() > nq:
                    v = v[:nq]
                vecs.append(v)
            except Exception as exc:
                skipped.append((layer_idx, f"{type(exc).__name__}:{exc}"))
        if not vecs:
            return None, {"lm_attention_reason": "no_layer_vectors", "skipped": skipped}
        stack = torch.stack(vecs, dim=0)
        lm_vec = stack.max(dim=0).values if str(cfg.localized_counterfactual_layer_aggregation) == "max" else stack.mean(dim=0)
        lm_vec = lm_vec / (lm_vec.sum() + 1e-8)
        return lm_vec, {
            "lm_attention_reason": "ok",
            "lm_layers_used": layers,
            "image_span_start": start,
            "image_span_end": end,
            "num_query_tokens": nq,
            "lm_layers_skipped": skipped,
        }

    @staticmethod
    def _extract_cross_attentions(output: AdapterOutput):
        raw = output.raw_outputs or {}
        if isinstance(raw, dict):
            return raw.get("qformer_cross_attentions")
        return None

    def _qformer_query_patch_matrix(self, output: AdapterOutput) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        cross = self._extract_cross_attentions(output)
        if cross is None or len(cross) == 0:
            raw = output.raw_outputs or {}
            err = raw.get("qformer_attention_error") if isinstance(raw, dict) else None
            return None, {"qformer_attention_reason": "no_qformer_cross_attentions", "qformer_attention_error": err}
        mats = []
        skipped = []
        for i, attn in enumerate(cross):
            try:
                # Expected [bs, heads, query_tokens, image_tokens]
                if attn is None or not torch.is_tensor(attn) or attn.dim() != 4:
                    skipped.append((i, "bad_shape"))
                    continue
                a = attn[0].detach().float().cpu().mean(dim=0)  # [query, patches]
                if a.numel() == 0:
                    skipped.append((i, "empty"))
                    continue
                mats.append(a)
            except Exception as exc:
                skipped.append((i, f"{type(exc).__name__}:{exc}"))
        if not mats:
            return None, {"qformer_attention_reason": "no_valid_cross_layers", "skipped": skipped}
        # Align query lengths and image-token lengths.
        q = min(m.shape[0] for m in mats)
        k = min(m.shape[1] for m in mats)
        mat = torch.stack([m[:q, :k] for m in mats], dim=0).mean(dim=0)  # [q, k]

        n = int(mat.shape[1])
        dropped_cls = False
        grid = int(math.sqrt(n))
        if grid * grid != n and n > 1:
            grid2 = int(math.sqrt(n - 1))
            if grid2 * grid2 == n - 1:
                mat = mat[:, 1:]
                n = n - 1
                grid = grid2
                dropped_cls = True
        if grid * grid != n:
            return None, {
                "qformer_attention_reason": "non_square_patch_count",
                "n_image_tokens": int(mat.shape[1]),
                "skipped": skipped,
            }
        mat = mat / (mat.sum(dim=1, keepdim=True) + 1e-8)
        return mat, {
            "qformer_attention_reason": "ok",
            "qformer_layers": int(len(mats)),
            "qformer_layers_skipped": skipped,
            "n_patches": int(n),
            "grid": int(grid),
            "dropped_cls_token": bool(dropped_cls),
        }

    def visual_attention_map(self, output: AdapterOutput, candidate_token_id: int, text: str, cfg: Any):
        lm_vec, lm_info = self._lm_query_attention(output, cfg)
        if lm_vec is None:
            return None, {"attention_reason": "no_lm_query_attention", **lm_info, "adapter": "minigpt4_official"}
        q2p, q_info = self._qformer_query_patch_matrix(output)
        if q2p is None:
            return None, {"attention_reason": "no_qformer_patch_attention", **lm_info, **q_info, "adapter": "minigpt4_official"}

        nq = min(lm_vec.numel(), q2p.shape[0])
        patch = torch.matmul(lm_vec[:nq].to(q2p.dtype), q2p[:nq, :])
        patch = patch.detach().float().cpu()
        patch = patch / (patch.sum() + 1e-8)
        n = patch.numel()
        grid = int(math.sqrt(n))
        if grid * grid != n:
            return None, {"attention_reason": "non_square_final_patch_grid", "n_patches": int(n), **lm_info, **q_info}
        heatmap = patch.reshape(grid, grid).numpy()
        heatmap = heatmap / (heatmap.sum() + 1e-8)
        return heatmap, {
            "attention_reason": "ok",
            "adapter": "minigpt4_official",
            "attention_query": "lm_last_token_to_qformer_queries_times_qformer_cross_attention",
            "candidate_token_id": int(candidate_token_id),
            "n_patches": int(n),
            "grid": int(grid),
            **lm_info,
            **q_info,
        }

