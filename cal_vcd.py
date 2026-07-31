from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

try:
    from .model_adapters.base import VLMAdapter
except Exception:
    from model_adapters.base import VLMAdapter


####################
# Configuration
####################


@dataclass
class CaLVCDConfig:
    """Model-agnostic configuration for CaL-VCD.

    The main candidate correction is always the signed visual-evidence delta

        z_real(c) - z_counterfactual(c).

    Use one of the visual-null presets below to reproduce the paper's binary,
    open-ended, visual-null-only, or visual-null-disabled settings.
    """

    seed: int = 42
    max_new_tokens: int = 128 #80 # Maybe use 80 for testing
    vocab_dir: Path = Path('data/vocab')

    # Nucleus-sampling controls used by standalone top_p and by
    # routed_vcd_top_p after CaL-VCD has produced its corrected logits.
    top_p: float = 0.9
    temperature: float = 1.0
    top_p_min_tokens_to_keep: int = 1

    #Candidate Identification and Token Filtering
    candidate_top_k: int = 10
    candidate_skip_stopwords: bool = True
    use_plausibility_constraint: bool = False
    plausibility_beta: float = 0.05 #Not used in final system


    #Hesitation Gate
    use_hesitation_gate: bool = True
    hesitation_gate_type: str = 'candidate_variance'
    hesitation_threshold: float = 0.5
    hesitation_margin_threshold: float = 0.15
    hesitation_layers: Sequence[int] | str = field(default_factory=lambda: [-8, -6, -4, -2])
    include_final_distribution_in_layer_instability: bool = True
    candidate_instability_threshold: float = 0.04


    #Candidate Localisation
    use_localized_counterfactuals: bool = True
    localized_counterfactual_mode: str = 'candidate'
    localized_counterfactual_attention_layers: Sequence[int] | str = field(default_factory=lambda: [-20, -16, -12, -8, -4])
    localized_counterfactual_top_patch_fraction: float = 0.15
    localized_counterfactual_mask_blur_radius: float = 8.0
    localized_counterfactual_layer_aggregation: str = 'mean'
    localized_counterfactual_fallback_to_global: bool = True

    candidate_perturbation: str = 'gaussian_blur'
    candidate_blur_radius: float = 4.0
    candidate_noise_seed_offset: int = 31337
    candidate_alpha: float = 1.0

    # Visual Null Branch
    use_visual_null_suppression: bool = False
    visual_null_only: bool = False
    visual_null_type: str = 'gray'
    visual_null_trigger_mode: str = 'null_dominance'
    visual_null_gamma: float = 0.5
    visual_null_real_conf_threshold: float = 0.25
    visual_null_conf_threshold: float = 0.005
    visual_null_ratio_threshold: float = 0.25
    visual_null_token_filter: str = 'visual_vocab'
    visual_null_min_token_chars: int = 2
    visual_null_blank_rgb: int = 127
    visual_null_seed_offset: int = 12345

    @classmethod
    def for_binary_tasks(cls) -> 'CaLVCDConfig':
        """Paper profile for POPE, MME, and AMBER-discriminative."""
        return cls(
            use_visual_null_suppression=True, visual_null_only=False, visual_null_type='gray',
            visual_null_trigger_mode='null_dominance', visual_null_token_filter='visual_vocab',
            visual_null_real_conf_threshold=0.25, visual_null_conf_threshold=0.005,
            visual_null_ratio_threshold=0.25, visual_null_gamma=0.50,
        )

    @classmethod
    def for_open_ended_tasks(cls) -> 'CaLVCDConfig':
        """Paper profile for AMBER-generative, CHAIR, and MMHal."""
        return cls(
            use_visual_null_suppression=True, visual_null_only=False, visual_null_type='gray',
            visual_null_trigger_mode='null_confidence', visual_null_token_filter='content',
            visual_null_conf_threshold=0.50, visual_null_gamma=0.20,
        )

    @classmethod
    def for_visual_null_only(cls) -> 'CaLVCDConfig':
        """Binary-task component ablation with candidate correction disabled."""
        cfg = cls.for_binary_tasks()
        cfg.visual_null_only = True
        return cfg

    @classmethod
    def without_visual_null(cls) -> 'CaLVCDConfig':
        """Candidate-localized CaL-VCD with the visual-null branch disabled."""
        return cls(use_visual_null_suppression=False, visual_null_only=False)


    # Value Checks
    def normalized(self) -> 'CaLVCDConfig':
        self.hesitation_layers = parse_int_list(self.hesitation_layers)
        self.localized_counterfactual_attention_layers = parse_int_list(self.localized_counterfactual_attention_layers)
        if not (0.0 < float(self.top_p) <= 1.0):
            raise ValueError(f'top_p must be in (0, 1], got {self.top_p}')
        if float(self.temperature) <= 0.0:
            raise ValueError(f'temperature must be > 0, got {self.temperature}')
        if int(self.top_p_min_tokens_to_keep) < 1:
            raise ValueError('top_p_min_tokens_to_keep must be >= 1')
        if int(self.candidate_top_k) < 1:
            raise ValueError('candidate_top_k must be >= 1')
        if not (0.0 < float(self.localized_counterfactual_top_patch_fraction) <= 1.0):
            raise ValueError('localized_counterfactual_top_patch_fraction must be in (0, 1]')
        return self

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out['vocab_dir'] = str(self.vocab_dir)
        out['hesitation_layers'] = parse_int_list(self.hesitation_layers)
        out['localized_counterfactual_attention_layers'] = parse_int_list(self.localized_counterfactual_attention_layers)
        return out


####################
# Token filtering
####################

#Tokens to filter to not check in the method - Allows system to focus on more important words
STOPWORDS = {
    '', ' ', '\n', 'the', 'a', 'an', 'and', 'or', 'of', 'to', 'with', 'without',
    'is', 'are', 'was', 'were', 'be', 'being', 'been', 'this', 'that', 'these',
    'those', 'it', 'its', 'there', 'in', 'on', 'at', 'for', 'from', 'by', 'as',
    'into', 'onto', 'up', 'down', 'out', 'over', 'under', 'near', 'has', 'have', 'had',
}
YES_NO_TOKENS = {'yes', 'no'}
VISUAL_VOCAB_FILENAMES = ( # Should just be 'objects.txt', attributes.txt, and relations.txt really
    'objects.txt', 'object.txt', 'coco_objects.txt', 'vg_objects.txt', 'vg_object.txt',
    'attributes.txt', 'attribute.txt', 'vg_attributes.txt', 'vg_attribute.txt',
    'relations.txt', 'relation.txt', 'relationships.txt', 'vg_relations.txt', 'vg_relationships.txt',
)
VISUAL_VOCAB_CACHE: Dict[Tuple[str, int], set[str]] = {}


def parse_int_list(value: Sequence[int] | str) -> List[int]:
    if isinstance(value, str):
        return [int(item.strip()) for item in value.split(',') if item.strip()]
    return [int(item) for item in value]


def clean_token(token_text: str) -> str:
    text = str(token_text).strip().lower()
    text = text.replace('▁', ' ').replace('Ġ', ' ')
    text = re.sub('[^a-z0-9\\s]', ' ', text)
    return re.sub('\\s+', ' ', text).strip()


def _read_visual_vocab_file(path: Path, min_chars: int) -> set[str]:
    vocabulary: set[str] = set()
    if not path.exists():
        return vocabulary
    try:
        lines = path.read_text(encoding='utf-8', errors='ignore').splitlines()
    except OSError:
        return vocabulary
    for raw_line in lines:
        first_field = re.split('[\\t,]', raw_line.strip(), maxsplit=1)[0]
        phrase = clean_token(first_field)
        if not phrase:
            continue
        words = [word for word in phrase.split() if word]
        entries = [phrase] if len(words) == 1 else [phrase, *words]
        for entry in entries:
            token = clean_token(entry)
            if len(token) >= min_chars and token not in STOPWORDS:
                vocabulary.add(token)
    return vocabulary


def load_visual_vocab(cfg: CaLVCDConfig) -> set[str]:
    vocab_dir = Path(cfg.vocab_dir)
    resolved = str(vocab_dir.resolve() if vocab_dir.exists() else vocab_dir)
    cache_key = (resolved, int(cfg.visual_null_min_token_chars))
    if cache_key in VISUAL_VOCAB_CACHE:
        return VISUAL_VOCAB_CACHE[cache_key]
    vocabulary: set[str] = set()
    for filename in VISUAL_VOCAB_FILENAMES:
        vocabulary.update(_read_visual_vocab_file(vocab_dir / filename, min_chars=int(cfg.visual_null_min_token_chars)))
    VISUAL_VOCAB_CACHE[cache_key] = vocabulary
    return vocabulary


def token_allowed_for_visual_null(token_text: str, cfg: CaLVCDConfig) -> Tuple[bool, str]:
    token = clean_token(token_text)
    if len(token) < int(cfg.visual_null_min_token_chars):
        return False, 'too_short'
    if token in STOPWORDS:
        return False, 'stopword'
    if token in YES_NO_TOKENS:
        return True, 'yes_no'
    if cfg.visual_null_token_filter == 'content':
        return True, 'content'
    if cfg.visual_null_token_filter == 'visual_vocab':
        allowed = token in load_visual_vocab(cfg)
        return allowed, 'visual_vocab' if allowed else 'visual_vocab_miss'
    raise ValueError(f'Unknown visual_null_token_filter={cfg.visual_null_token_filter}')


####################
# Image perturbations and localization
####################


def perturb_gaussian_blur(image: Image.Image, radius: float = 4.0) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def perturb_noise(image: Image.Image, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(int(seed))
    array = np.asarray(image.convert('RGB'))
    noise = rng.integers(0, 256, size=array.shape, dtype=np.uint8)
    return Image.fromarray(noise)


def perturb_solid(image: Image.Image, value: int | Tuple[int, int, int]) -> Image.Image:
    if isinstance(value, tuple):
        color = tuple(int(np.clip(channel, 0, 255)) for channel in value)
    else:
        scalar = int(np.clip(value, 0, 255))
        color = (scalar, scalar, scalar)
    return Image.new('RGB', image.size, color)


def perturb_mean_image_value(image: Image.Image) -> Image.Image:
    array = np.asarray(image.convert('RGB'), dtype=np.float32)
    mean_color = tuple(int(np.clip(channel, 0, 255)) for channel in array.reshape(-1, 3).mean(axis=0))
    return perturb_solid(image, mean_color)


def perturb_candidate(image: Image.Image, cfg: CaLVCDConfig, *, seed_extra: int = 0) -> Image.Image:
    mode = cfg.candidate_perturbation
    if mode == 'gaussian_blur': #default
        return perturb_gaussian_blur(image, radius=cfg.candidate_blur_radius)
    if mode == 'gray_mask':
        return perturb_solid(image, 127)
    if mode == 'zero_mask':
        return perturb_solid(image, 0)
    if mode == 'noise':
        return perturb_noise(image, seed=int(cfg.seed) + int(cfg.candidate_noise_seed_offset) + int(seed_extra))
    if mode == 'mean_image_value':
        return perturb_mean_image_value(image)
    raise ValueError(f'Unknown candidate_perturbation={mode}')
PROJECTED_VISUAL_NULL_MODES = {'zero_visual_embeddings', 'shuffle_visual_tokens'}


def is_projected_visual_null_mode(mode: str) -> bool:
    return str(mode).strip().lower() in PROJECTED_VISUAL_NULL_MODES

#Makes the visual null image - doesnt use it yet, this is just making it
def make_visual_null_image(image: Image.Image, cfg: CaLVCDConfig) -> Image.Image:
    mode = cfg.visual_null_type
    if mode == 'gray':
        return perturb_solid(image, cfg.visual_null_blank_rgb)
    if mode == 'black':
        return perturb_solid(image, 0)
    if mode == 'noise':
        return perturb_noise(image, seed=int(cfg.seed) + int(cfg.visual_null_seed_offset))
    if is_projected_visual_null_mode(mode): #an alternate version of visual null is used which is more complex
        raise RuntimeError(f'{mode} is an embedding-space visual null and must be executed through adapter.forward_logits_visual_null().')
    raise ValueError(f'Unknown visual_null_type={mode}')


def blend_with_mask(original: Image.Image, counterfactual: Image.Image, mask: np.ndarray) -> Image.Image:
    original_array = np.asarray(original.convert('RGB'), dtype=np.float32)
    counterfactual_array = np.asarray(counterfactual.convert('RGB'), dtype=np.float32)
    mask_array = np.asarray(mask, dtype=np.float32)
    if mask_array.ndim == 2:
        mask_array = mask_array[..., None]
    output = original_array * (1.0 - mask_array) + counterfactual_array * mask_array
    return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8))


def attention_heatmap_to_pixel_mask(heatmap: np.ndarray, image: Image.Image, cfg: CaLVCDConfig) -> np.ndarray:
    heatmap = np.asarray(heatmap, dtype=np.float32)
    flat = heatmap.reshape(-1)
    retained = max(1, int(len(flat) * float(cfg.localized_counterfactual_top_patch_fraction)))
    threshold = np.partition(flat, -retained)[-retained]
    patch_mask = (heatmap >= threshold).astype(np.float32)
    mask_image = Image.fromarray((patch_mask * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    blur_radius = float(cfg.localized_counterfactual_mask_blur_radius)
    if blur_radius > 0.0:
        mask_image = mask_image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    mask = np.asarray(mask_image, dtype=np.float32) / 255.0
    if mask.max() > 0.0:
        mask = mask / mask.max()
    return mask


def localized_perturb_candidate(image: Image.Image, mask: np.ndarray, cfg: CaLVCDConfig, *, seed_extra: int = 0) -> Image.Image:
    counterfactual = perturb_candidate(image, cfg, seed_extra=seed_extra)
    return blend_with_mask(image, counterfactual, mask)


####################
# Candidate selection and hesitation
####################

#Collects top candidate tokens
def top_candidate_tokens(logits: torch.Tensor, adapter: VLMAdapter, cfg: CaLVCDConfig):
    probabilities = F.softmax(logits.float(), dim=-1)
    top = torch.topk(probabilities, k=min(int(cfg.candidate_top_k), probabilities.shape[-1]), dim=-1)
    candidates = []
    diagnostics = []
    for token_id, probability in zip(top.indices[0].tolist(), top.values[0].tolist()):
        token_text = adapter.decode_token(int(token_id))
        cleaned = clean_token(token_text)
        if cfg.candidate_skip_stopwords and cleaned in STOPWORDS:
            diagnostics.append({'token_id': int(token_id), 'token': token_text, 'probability': float(probability), 'skipped': 'stopword'})
            continue
        candidates.append((int(token_id), token_text, float(probability)))
        diagnostics.append({'token_id': int(token_id), 'token': token_text, 'clean_token': cleaned, 'probability': float(probability), 'skipped': None})
    return candidates, diagnostics

## Largely unused in main system - can be IGNORED
def is_plausible_candidate(logits: torch.Tensor, token_id: int, cfg: CaLVCDConfig) -> bool:
    if not cfg.use_plausibility_constraint:
        return True
    best_logit = logits.max(dim=-1).values[0]
    threshold = best_logit + math.log(max(float(cfg.plausibility_beta), 1e-08))
    return bool(logits[0, int(token_id)] >= threshold)


def candidate_distribution_from_logits(logits: torch.Tensor, token_ids: List[int]) -> torch.Tensor:
    return F.softmax(logits[0, token_ids].float(), dim=-1)


def selected_layer_logits(hidden_states, adapter: VLMAdapter, cfg: CaLVCDConfig) -> List[torch.Tensor]:
    outputs: List[torch.Tensor] = []
    if hidden_states is None:
        return outputs
    for layer_index in parse_int_list(cfg.hesitation_layers):
        try:
            outputs.append(adapter.hidden_state_to_logits(hidden_states[layer_index]))
        except (IndexError, RuntimeError, AttributeError):
            continue
    return outputs


def jsd_contribution(final_distribution: torch.Tensor, layer_distributions: List[torch.Tensor]) -> torch.Tensor:
    if not layer_distributions:
        return torch.zeros_like(final_distribution)
    stack = torch.stack([final_distribution, *layer_distributions], dim=0)
    mixture = stack.mean(dim=0).clamp_min(1e-08)
    contribution = (stack * (stack.clamp_min(1e-08).log() - mixture.log())).mean(dim=0)
    denominator = math.log(stack.shape[0]) if stack.shape[0] > 1 else 1.0
    return contribution / max(denominator, 1e-08)

#Score candidate hesitation
def candidate_hesitation_score(candidates, logits_original: torch.Tensor, hidden_states, adapter: VLMAdapter, cfg: CaLVCDConfig) -> Dict[str, Any]:
    token_ids = [token_id for token_id, _, _ in candidates]
    if not token_ids:
        return {'active': False, 'reason': 'no_candidates', 'candidate_gate_scores': {}}
    gate_type = cfg.hesitation_gate_type
    final_distribution = candidate_distribution_from_logits(logits_original, token_ids)
    layer_logits = selected_layer_logits(hidden_states, adapter, cfg)
    layer_distributions = [candidate_distribution_from_logits(layer_logit, token_ids) for layer_logit in layer_logits]
    result: Dict[str, Any] = {'gate_type': gate_type, 'active': False, 'candidate_gate_scores': {}, 'num_layers': len(layer_distributions)}
    if gate_type in {'candidate_variance', 'candidate_jsd'}:
        if not layer_distributions:
            scores = torch.zeros_like(final_distribution)
        elif gate_type == 'candidate_variance':
            distributions = list(layer_distributions)
            if cfg.include_final_distribution_in_layer_instability:
                distributions.append(final_distribution)
            scores = torch.stack(distributions, dim=0).var(dim=0, unbiased=False)
        else:
            scores = jsd_contribution(final_distribution, layer_distributions)
        active_any = False
        for candidate_index, token_id in enumerate(token_ids):
            score = float(scores[candidate_index].detach().cpu().item())
            active = score >= float(cfg.candidate_instability_threshold)
            active_any = active_any or active
            result['candidate_gate_scores'][str(token_id)] = {'score': score, 'active': bool(active), 'threshold': float(cfg.candidate_instability_threshold), 'reason': gate_type}
        result['active'] = bool(active_any)
        result['score'] = max((item['score'] for item in result['candidate_gate_scores'].values()), default=0.0)
        return result
    if gate_type == 'agreement':
        layer_winners = [int(torch.argmax(distribution).item()) for distribution in layer_distributions]
        if not layer_winners:
            score = 0.0
        else:
            final_winner = int(torch.argmax(final_distribution).item())
            score = sum(winner != final_winner for winner in layer_winners) / len(layer_winners)
        result.update({'score': float(score), 'threshold': float(cfg.hesitation_threshold), 'active': bool(score >= float(cfg.hesitation_threshold))})
        return result
    if gate_type == 'margin':
        top_values = torch.topk(final_distribution, k=min(2, final_distribution.numel())).values
        margin = float((top_values[0] - top_values[1]).detach().cpu().item()) if top_values.numel() >= 2 else 1.0
        result.update({'score': margin, 'threshold': float(cfg.hesitation_margin_threshold), 'active': bool(margin <= float(cfg.hesitation_margin_threshold))})
        return result
    raise ValueError(f'Unknown hesitation_gate_type={gate_type}')


####################
# Diagnostics and timing
####################


def init_timing() -> Dict[str, Any]:
    return {
        'started_at': time.time(), 'total_wall_time_sec': 0.0,
        'num_generated_tokens': 0, 'num_steps': 0,
        'num_forward_logits': 0, 'num_forward_attn': 0, 'num_forward_hidden': 0,
        'num_visual_null_forwards': 0, 'num_candidate_counterfactual_forwards': 0,
        'sum_active_candidates': 0, 'sum_corrected_candidates': 0,
    }


def finalise_timing(timing: Dict[str, Any], generated_tokens: int) -> Dict[str, Any]:
    output = dict(timing)
    output['num_generated_tokens'] = int(generated_tokens)
    output['num_steps'] = int(output.get('num_steps', generated_tokens))
    total_time = float(output.get('total_wall_time_sec', 0.0))
    token_count = max(1, int(output['num_generated_tokens']))
    step_count = max(1, int(output['num_steps']))
    output['ms_per_token'] = 1000.0 * total_time / token_count
    forward_passes = int(output.get('num_forward_logits', 0)) + int(output.get('num_forward_attn', 0)) + int(output.get('num_forward_hidden', 0))
    output['avg_forward_passes_per_step'] = forward_passes / step_count
    output['avg_active_candidates_per_step'] = float(output.get('sum_active_candidates', 0)) / step_count
    output['avg_corrected_candidates_per_step'] = float(output.get('sum_corrected_candidates', 0)) / step_count
    return output


def text_with_candidate(adapter: VLMAdapter, prompt: str, generated_ids: List[int], candidate_id: int) -> str:
    return prompt + adapter.decode_ids(generated_ids + [candidate_id])


####################
# Visual-null suppression
####################


@torch.no_grad()
def apply_visual_null_suppression(adapter: VLMAdapter, image: Image.Image, text: str, logits_original: torch.Tensor, final_logits: torch.Tensor, candidates, cfg: CaLVCDConfig, timing: Optional[Dict[str, Any]] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    info: Dict[str, Any] = {
        'enabled': bool(cfg.use_visual_null_suppression), 'applied': False,
        'checked': 0, 'suppressed': 0, 'visual_null_type': cfg.visual_null_type,
        'visual_null_space': 'projected_visual_embeddings' if is_projected_visual_null_mode(cfg.visual_null_type) else 'pixel',
        'trigger_mode': cfg.visual_null_trigger_mode, 'gamma': float(cfg.visual_null_gamma),
        'top_k': int(cfg.candidate_top_k),
        'real_conf_threshold': float(cfg.visual_null_real_conf_threshold),
        'null_conf_threshold': float(cfg.visual_null_conf_threshold),
        'ratio_threshold': float(cfg.visual_null_ratio_threshold),
        'token_filter': cfg.visual_null_token_filter, 'tokens': [],
    }
    if not cfg.use_visual_null_suppression or not candidates:
        return final_logits, info

    if timing is not None:
        timing['num_forward_logits'] += 1
        timing['num_visual_null_forwards'] += 1
    if is_projected_visual_null_mode(cfg.visual_null_type):
        forward_visual_null = getattr(adapter, 'forward_logits_visual_null', None)
        if not callable(forward_visual_null):
            raise NotImplementedError(f"Adapter {type(adapter).__name__} does not implement projected visual-null mode '{cfg.visual_null_type}'.")
        logits_null = forward_visual_null(image, text, mode=cfg.visual_null_type, seed=int(cfg.seed) + int(cfg.visual_null_seed_offset)).logits
    else:
        null_image = make_visual_null_image(image, cfg)
        logits_null = adapter.forward_logits(null_image, text).logits
    probabilities_null = F.softmax(logits_null.float(), dim=-1)

    for token_id, token_text, probability_real in candidates:
        p_real = float(probability_real)
        p_null = float(probabilities_null[0, token_id].detach().cpu().item())
        null_to_real_ratio = p_null / max(p_real, 1e-08)
        token_allowed, filter_reason = token_allowed_for_visual_null(token_text, cfg)
        null_dominant = p_real >= float(cfg.visual_null_real_conf_threshold) and p_null >= float(cfg.visual_null_conf_threshold) and null_to_real_ratio >= float(cfg.visual_null_ratio_threshold)
        should_suppress = False
        reason = 'inactive'
        if not token_allowed:
            reason = 'token_filter'
        elif cfg.visual_null_trigger_mode == 'null_dominance':
            should_suppress = null_dominant
            reason = 'null_dominance' if should_suppress else 'below_threshold'
        elif cfg.visual_null_trigger_mode == 'null_confidence':
            should_suppress = p_null >= float(cfg.visual_null_conf_threshold)
            reason = 'null_confidence' if should_suppress else 'below_null_threshold'
        else:
            raise ValueError(f'Unknown visual_null_trigger_mode={cfg.visual_null_trigger_mode}')
        penalty = 0.0
        if should_suppress:
            penalty = float(cfg.visual_null_gamma)
            final_logits[0, token_id] -= penalty
            info['applied'] = True
            info['suppressed'] += 1
        info['checked'] += 1
        info['tokens'].append({
            'token_id': int(token_id), 'token': token_text, 'clean_token': clean_token(token_text),
            'p_real': p_real, 'p_null': p_null, 'null_to_real_ratio': float(null_to_real_ratio),
            'token_allowed': bool(token_allowed), 'token_filter_reason': filter_reason,
            'null_dominant': bool(null_dominant), 'applied': bool(should_suppress),
            'penalty': penalty, 'reason': reason,
        })
    return final_logits, info


####################
# CaL-VCD decoding
####################


@torch.no_grad()
def cal_vcd_step(adapter: VLMAdapter, image: Image.Image, text: str, prompt: str, generated_ids: List[int], cfg: CaLVCDConfig, timing: Optional[Dict[str, Any]] = None, selection_mode: str = 'greedy'):
    if timing is None:
        timing = init_timing()
    timing['num_steps'] += 1

    if cfg.use_hesitation_gate and not cfg.visual_null_only:
        timing['num_forward_hidden'] += 1
        original_output = adapter.forward_logits_hidden(image, text)
        hidden_states = original_output.hidden_states
    else:
        timing['num_forward_logits'] += 1
        original_output = adapter.forward_logits(image, text)
        hidden_states = None

    logits_original = original_output.logits
    candidates, candidate_info = top_candidate_tokens(logits_original, adapter, cfg)

    if cfg.visual_null_only:
        hesitation = {'active': False, 'reason': 'visual_null_only', 'candidate_gate_scores': {}}
        candidate_correction_active = False
    elif cfg.use_hesitation_gate:
        hesitation = candidate_hesitation_score(candidates, logits_original, hidden_states, adapter, cfg)
        candidate_correction_active = bool(hesitation.get('active', False))
    else:
        hesitation = {'active': True, 'reason': 'hesitation_disabled', 'candidate_gate_scores': {}}
        candidate_correction_active = True

    original_id = int(torch.argmax(logits_original, dim=-1).item())
    original_token = adapter.decode_token(original_id)
    final_logits = logits_original.clone()
    guard = {
        'checked': 0, 'corrected': 0, 'skipped': 0,
        'candidate_gate_active': 0, 'candidate_gate_skipped': 0,
        'localized_counterfactual_used_candidates': 0,
        'localized_counterfactual_fallback_candidates': 0,
        'visual_null_checked': 0, 'visual_null_suppression_applied': 0,
        'visual_null_suppressed_tokens': 0,
    }
    localized_candidate_info = []

    if candidate_correction_active and candidates:
        candidate_gate_scores = hesitation.get('candidate_gate_scores', {})
        shared_logits_counterfactual = None
        shared_localization_info: Dict[str, Any] = {}

        if cfg.localized_counterfactual_mode == 'step':
            mask = None
            if cfg.use_localized_counterfactuals:
                try:
                    timing['num_forward_attn'] += 1
                    attention_output = adapter.forward_logits_attn(image, text)
                    heatmap, attention_info = adapter.visual_attention_map(attention_output, original_id, text, cfg)
                    if heatmap is not None:
                        mask = attention_heatmap_to_pixel_mask(heatmap, image, cfg)
                        shared_localization_info.update({'localized_counterfactual_available': True, 'localized_counterfactual_reason': 'ok', **(attention_info or {})})
                    else:
                        shared_localization_info.update({'localized_counterfactual_available': False, 'localized_counterfactual_reason': 'attention_heatmap_none', **(attention_info or {})})
                except Exception as error:
                    shared_localization_info.update({'localized_counterfactual_available': False, 'localized_counterfactual_reason': f'attention_failed:{type(error).__name__}:{error}'})
            counterfactual_image = localized_perturb_candidate(image, mask, cfg, seed_extra=len(generated_ids)) if mask is not None else perturb_candidate(image, cfg, seed_extra=len(generated_ids))
            timing['num_forward_logits'] += 1
            timing['num_candidate_counterfactual_forwards'] += 1
            shared_logits_counterfactual = adapter.forward_logits(counterfactual_image, text).logits

        for token_id, token_text, probability in candidates:
            guard['checked'] += 1
            gate = candidate_gate_scores.get(str(token_id), {})
            if cfg.use_hesitation_gate and cfg.hesitation_gate_type in {'candidate_variance', 'candidate_jsd'} and not gate.get('active', False):
                guard['candidate_gate_skipped'] += 1
                continue
            guard['candidate_gate_active'] += 1
            if not is_plausible_candidate(logits_original, token_id, cfg):
                guard['skipped'] += 1
                continue

            candidate_debug: Dict[str, Any] = {'candidate_token': token_text, 'candidate_token_id': int(token_id), 'candidate_probability': float(probability), 'candidate_gate': gate}
            if shared_logits_counterfactual is not None:
                logits_counterfactual = shared_logits_counterfactual
                candidate_debug.update({'localized_counterfactual_mode': 'step', **shared_localization_info})
            else:
                mask = None
                if cfg.use_localized_counterfactuals:
                    try:
                        candidate_text = text_with_candidate(adapter, prompt, generated_ids, token_id)
                        timing['num_forward_attn'] += 1
                        attention_output = adapter.forward_logits_attn(image, candidate_text)
                        heatmap, attention_info = adapter.visual_attention_map(attention_output, token_id, candidate_text, cfg)
                        if heatmap is not None:
                            mask = attention_heatmap_to_pixel_mask(heatmap, image, cfg)
                            candidate_debug.update({'localized_counterfactual_available': True, 'localized_counterfactual_reason': 'ok', **(attention_info or {})})
                        else:
                            candidate_debug.update({'localized_counterfactual_available': False, 'localized_counterfactual_reason': 'attention_heatmap_none', **(attention_info or {})})
                    except Exception as error:
                        candidate_debug.update({'localized_counterfactual_available': False, 'localized_counterfactual_reason': f'attention_failed:{type(error).__name__}:{error}'})
                if mask is not None:
                    counterfactual_image = localized_perturb_candidate(image, mask, cfg, seed_extra=int(token_id) + len(generated_ids))
                    guard['localized_counterfactual_used_candidates'] += 1
                else:
                    guard['localized_counterfactual_fallback_candidates'] += 1
                    if cfg.use_localized_counterfactuals and not cfg.localized_counterfactual_fallback_to_global:
                        localized_candidate_info.append(candidate_debug)
                        continue
                    counterfactual_image = perturb_candidate(image, cfg, seed_extra=int(token_id) + len(generated_ids))
                timing['num_forward_logits'] += 1
                timing['num_candidate_counterfactual_forwards'] += 1
                logits_counterfactual = adapter.forward_logits(counterfactual_image, text).logits

            signed_delta = logits_original[0, token_id] - logits_counterfactual[0, token_id]
            update = float(cfg.candidate_alpha) * signed_delta
            final_logits[0, token_id] = logits_original[0, token_id] + update
            guard['corrected'] += 1
            candidate_debug.update({'signed_delta': float(signed_delta.detach().cpu().item()), 'applied_update': float(update.detach().cpu().item())})
            localized_candidate_info.append(candidate_debug)

    final_logits, visual_null_info = apply_visual_null_suppression(adapter, image, text, logits_original, final_logits, candidates, cfg, timing=timing)
    guard['visual_null_checked'] = int(visual_null_info.get('checked', 0))
    guard['visual_null_suppression_applied'] = int(bool(visual_null_info.get('applied', False)))
    guard['visual_null_suppressed_tokens'] = int(visual_null_info.get('suppressed', 0))
    timing['sum_active_candidates'] += int(guard.get('candidate_gate_active', 0))
    timing['sum_corrected_candidates'] += int(guard.get('corrected', 0))

    next_id, selection_info = select_token_from_logits(final_logits, cfg=cfg, selection_mode=selection_mode)
    if candidate_correction_active and candidates:
        reason = 'cal_vcd'
    elif visual_null_info.get('applied', False):
        reason = 'visual_null_suppression'
    elif not candidates:
        reason = 'no_candidates'
    else:
        reason = 'stable_candidates'
    return next_id, {
        'triggered': bool(candidate_correction_active and candidates or visual_null_info.get('applied', False)),
        'reason': reason, 'candidate_pool': candidate_info,
        'original_chosen_token': original_token, 'chosen_token': adapter.decode_token(next_id),
        'changed_choice': next_id != original_id, 'selection_mode': selection_mode,
        'sampling': selection_info, 'hesitation': hesitation, 'guard': guard,
        'localized_counterfactual': {
            'mode': cfg.localized_counterfactual_mode,
            'visual_null_suppression': visual_null_info,
            'candidates': localized_candidate_info,
        },
    }


####################
# Baselines and generation
####################


@torch.no_grad()
def greedy_step(adapter: VLMAdapter, image: Image.Image, text: str, timing: Optional[Dict[str, Any]] = None):
    if timing is not None:
        timing['num_steps'] += 1
        timing['num_forward_logits'] += 1
    output = adapter.forward_logits(image, text)
    next_id = int(torch.argmax(output.logits, dim=-1).item())
    return (next_id, {'triggered': False, 'reason': 'greedy', 'chosen_token': adapter.decode_token(next_id), 'guard': {'checked': 0, 'corrected': 0}})


def top_p_sample_from_logits(logits: torch.Tensor, *, top_p: float, temperature: float, min_tokens_to_keep: int = 1) -> Tuple[int, Dict[str, Any]]:
    """Sample one token using nucleus sampling."""
    top_p = float(top_p)
    temperature = float(temperature)
    min_tokens_to_keep = max(1, int(min_tokens_to_keep))
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f'top_p must be in (0, 1], got {top_p}')
    if temperature <= 0.0:
        raise ValueError(f'temperature must be > 0, got {temperature}')
    scaled_logits = logits.float() / temperature
    sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
    sorted_probabilities = F.softmax(sorted_logits, dim=-1)
    cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
    sorted_remove = cumulative_probabilities > top_p
    sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
    sorted_remove[..., 0] = False
    sorted_remove[..., :min_tokens_to_keep] = False
    remove_mask = torch.zeros_like(sorted_remove, dtype=torch.bool)
    remove_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
    filtered_logits = scaled_logits.masked_fill(remove_mask, float('-inf'))
    probabilities = F.softmax(filtered_logits, dim=-1)
    if not torch.isfinite(probabilities).all() or float(probabilities.sum().item()) <= 0.0:
        next_id = int(torch.argmax(logits, dim=-1).item())
        return (next_id, {'fallback': 'argmax_invalid_sampling_distribution', 'top_p': top_p, 'temperature': temperature, 'num_retained_tokens': 1, 'sampled_probability': 1.0})
    sampled = torch.multinomial(probabilities, num_samples=1)
    next_id = int(sampled.item())
    retained = int((~remove_mask).sum(dim=-1)[0].item())
    sampled_probability = float(probabilities[0, next_id].detach().cpu().item())
    return (next_id, {'fallback': None, 'top_p': top_p, 'temperature': temperature, 'num_retained_tokens': retained, 'sampled_probability': sampled_probability})


def select_token_from_logits(logits: torch.Tensor, *, cfg: CaLVCDConfig, selection_mode: str) -> Tuple[int, Optional[Dict[str, Any]]]:
    if selection_mode == 'greedy':
        return int(torch.argmax(logits, dim=-1).item()), None
    if selection_mode == 'top_p':
        return top_p_sample_from_logits(logits, top_p=cfg.top_p, temperature=cfg.temperature, min_tokens_to_keep=cfg.top_p_min_tokens_to_keep)
    raise ValueError(f'Unknown selection_mode={selection_mode}; expected greedy or top_p')


@torch.no_grad()
def top_p_step(adapter: VLMAdapter, image: Image.Image, text: str, cfg: CaLVCDConfig, timing: Optional[Dict[str, Any]] = None):
    if timing is not None:
        timing['num_steps'] += 1
        timing['num_forward_logits'] += 1
    output = adapter.forward_logits(image, text)
    next_id, sample_info = select_token_from_logits(output.logits, cfg=cfg, selection_mode='top_p')
    return (next_id, {'triggered': False, 'reason': 'top_p', 'chosen_token': adapter.decode_token(next_id), 'sampling': sample_info, 'guard': {'checked': 0, 'corrected': 0}})


def generate(adapter: VLMAdapter, image: Image.Image, user_prompt: str, cfg: Optional[CaLVCDConfig] = None, mode: str = 'cal_vcd', max_new_tokens: Optional[int] = None, prompt_is_formatted: bool = False):
    cfg = (cfg or CaLVCDConfig()).normalized()
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    requires_attentions = bool(mode in {'cal_vcd', 'cal_vcd_top_p'} and cfg.use_localized_counterfactuals and (not cfg.visual_null_only))
    adapter.load(require_attentions=requires_attentions)
    prompt = user_prompt if prompt_is_formatted else adapter.build_prompt(user_prompt)
    text = prompt
    generated_ids: List[int] = []
    logs: List[Dict[str, Any]] = []
    eos_id = adapter.eos_token_id()
    steps = int(max_new_tokens if max_new_tokens is not None else cfg.max_new_tokens)
    timing = init_timing()
    started = time.perf_counter()
    for step in range(steps):
        if mode == 'greedy':
            next_id, debug = greedy_step(adapter, image, text, timing=timing)
        elif mode == 'top_p':
            next_id, debug = top_p_step(adapter, image, text, cfg, timing=timing)
        elif mode == 'cal_vcd':
            next_id, debug = cal_vcd_step(adapter, image, text, prompt, generated_ids, cfg, timing=timing, selection_mode='greedy')
        elif mode == 'cal_vcd_top_p':
            next_id, debug = cal_vcd_step(adapter, image, text, prompt, generated_ids, cfg, timing=timing, selection_mode='top_p')
        else:
            raise ValueError(f'Unknown generation mode={mode}. Supported modes: greedy, top_p, cal_vcd, cal_vcd_top_p.')
        generated_ids.append(next_id)
        debug['step'] = step
        logs.append(debug)
        if eos_id is not None and int(next_id) == int(eos_id):
            break
        text = prompt + adapter.decode_ids(generated_ids)
    timing['total_wall_time_sec'] = time.perf_counter() - started
    logs.append({'event': 'timing_summary', 'timing': finalise_timing(timing, len(generated_ids))})
    return (adapter.decode_ids(generated_ids), logs)


def save_generation_json(path: str | Path, output: str, logs: List[Dict[str, Any]], cfg: CaLVCDConfig) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({'output': output, 'config': cfg.to_dict(), 'logs': logs}, indent=2), encoding='utf-8')

