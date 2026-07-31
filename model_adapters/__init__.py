from .base import AdapterOutput, VLMAdapter
from .instructblip_hf import InstructBLIPHFAdapter
from .llava_hf import LLaVAHFAdapter
from .minigpt4_official import MiniGPT4Adapter
from .qwen3_vl_hf import Qwen3VLHFAdapter

__all__ = [
    "AdapterOutput",
    "VLMAdapter",
    "LLaVAHFAdapter",
    "InstructBLIPHFAdapter",
    "MiniGPT4Adapter",
    "Qwen3VLHFAdapter",
]


##### OLD VERSION

# from .base import AdapterOutput, VLMAdapter
# from .llava_hf import LLaVAHFAdapter, LLaVAOriginalAdapter, LlavaHFAdapter, LlavaOriginalAdapter
# from .llava_liuhaotian import (
#     LLaVALiuhaotianAdapter,
#     LLaVAOriginalRepoAdapter,
#     LlavaOriginalRepoAdapter,
#     LlavaLiuhaotianAdapter,
# )

# __all__ = [
#     "AdapterOutput",
#     "VLMAdapter",
#     "LLaVAHFAdapter",
#     "LLaVAOriginalAdapter",
#     "LlavaHFAdapter",
#     "LlavaOriginalAdapter",
#     "LLaVALiuhaotianAdapter",
#     "LLaVAOriginalRepoAdapter",
#     "LlavaOriginalRepoAdapter",
#     "LlavaLiuhaotianAdapter",
# ]
# from .instructblip_hf import InstructBLIPHFAdapter, InstructBLIPAdapter, InstructBlipAdapter, InstructBlipHFAdapter
# from .minigpt4_official import MiniGPT4Adapter, MiniGPT4OfficialAdapter, MiniGPT4UniversalAdapter

# from .qwen3_vl_hf import Qwen3VLHFAdapter, QwenVLHFAdapter, Qwen3VLAdapter
