"""Strata: the engine for models too big for 2× T4, where llama.cpp needs every weight in GPU memory.

Strata keeps the dense weights on the GPUs, caches the most-used experts in GPU memory and leaves the rest in RAM or
on disk, so a 58 GB MoE model runs on Kaggle's free 2× T4 (https://github.com/Niko1221/Strata).
"""
from dataclasses import dataclass

LLAMA = "llama"
STRATA = "strata"


@dataclass
class StrataModel:
    family: str  # strata launch --family
    model: str  # strata launch --model
    label: str  # what kagllm shows in the model picker
    gb: float  # what Strata downloads
    context: str  # --context; the value we tested (see notebook.build_strata for the smaller retry)
    note: str
    repos: tuple[str, ...] = ()  # Hugging Face repos whose files this entry runs
    retry_context: str = "128k"  # the context tried when the one above never starts serving
    raw: str = ""  # file names copied straight from the repo: Strata prepared the others, so only those are cached


# Add a model: copy its `strata launch --family X --model Y` line and its Hugging Face repo from Strata's
# docs/MODELS.md, with the download size and context from a real Kaggle run. Only add ones kagllm has actually run:
# an untested entry promises a URL that may never appear.
STRATA_MODELS = [
    StrataModel(
        family="coder",
        model="IQ1_M",
        label="Qwen3.8 Flash-Next Coder IQ1_M",
        gb=58.4,
        context="256k",
        note="best for coding; tested on Kaggle 2× T4",
        repos=("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",),
        # The repo's own two GGUF parts (checked from its file list); confirm against a real [strata] data listing.
        raw="Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M",
    ),
]


def find_repo(repo: str) -> StrataModel | None:
    """Which catalog entry runs a repo the user typed, so it is served by Strata instead of llama.cpp."""
    wanted = repo.strip().rstrip("/").lower()
    for entry in STRATA_MODELS:
        if wanted in {r.lower() for r in entry.repos}:
            return entry
    return None


def name_for(entry: StrataModel) -> str:
    """The model name kagllm shows and hands to clients; Strata ignores the name a request asks for."""
    return entry.label.lower().replace(" ", "-")
