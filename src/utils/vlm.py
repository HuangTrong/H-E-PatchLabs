"""Vision-language encoders (CONCH, PLIP, BiomedCLIP) behind one interface.

Backends and why the order matters
----------------------------------
1. **CONCH** (``MahmoodLab/conch``) -- strongest pathology VLM, gated weights.
2. **PLIP** (``vinid/plip``) -- open, trained on pathology Twitter image-text pairs.
3. **BiomedCLIP** (``microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224``)
   -- open, general biomedical (PMC-15M): weaker on H&E than the two above but
   always downloadable, so it is the last-resort fallback.

``load_vlm("auto")`` tries them in that order and stops at the first one that
loads. The downgrade is **loud** (a warning naming the exact cause) and the
encoder records ``fallback_from``, which the pipeline writes into its outputs --
a run is never silently downgraded without a trace. Naming a backend explicitly
never falls back; it fails with setup instructions instead.

Three APIs, three sets of gotchas -- all normalised here
--------------------------------------------------------
CONCH (``conch.open_clip_custom``)::

    model, preprocess = create_model_from_pretrained("conch_ViT-B-16", source, device=device)
    tokens = tokenize(texts=prompts, tokenizer=get_tokenizer())   # module fn, NOT tokenizer(prompts)
    model.encode_image(x, proj_contrast=True, normalize=True)     # contrastive space, shared with text
    model.encode_image(x, proj_contrast=False, normalize=False)   # pre-projection, for MIL only

PLIP (``transformers`` CLIP)::

    processor(text=..., padding=True, truncation=True, max_length=77)
    model.get_text_features(**tokens) / model.get_image_features(pixel_values=...)

BiomedCLIP (``open_clip``)::

    model, preprocess = create_model_from_pretrained("hf-hub:microsoft/BiomedCLIP-...")
    tokenizer = get_tokenizer("hf-hub:microsoft/BiomedCLIP-...")
    tokens = tokenizer(prompts, context_length=256)               # 256, not CLIP's 77
    model.encode_text(tokens) / model.encode_image(pixel_values)

Each backend also ships its own image preprocessing (different normalization
constants and input sizes), so ``encoder.preprocess`` must always be used rather
than a hand-rolled CLIP transform.

Embeddings from different backends are NOT interchangeable: features extracted
with one cannot be scored against another's text tower. The active backend is
therefore recorded in the .h5 attributes and in the cohort report.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

LOGGER = logging.getLogger("vlm")

CONCH_MODEL_CFG = "conch_ViT-B-16"
CONCH_HF_SOURCE = "hf_hub:MahmoodLab/conch"
PLIP_MODEL_ID = "vinid/plip"
BIOMEDCLIP_MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDCLIP_CONTEXT_LENGTH = 256

BACKENDS = ("conch", "plip", "biomedclip")
AUTO_ORDER = ("conch", "plip", "biomedclip")

# Embeddings for zero-shot prompt scoring must live in the contrastive space.
CONCH_CONTRASTIVE_KWARGS = {"proj_contrast": True, "normalize": True}
# Pre-projection embeddings, what CONCH recommends for MIL / linear probing.
CONCH_MIL_KWARGS = {"proj_contrast": False, "normalize": False}

SETUP_HINT = (
    "Backend setup:\n"
    "  CONCH      : accept https://huggingface.co/MahmoodLab/conch, then\n"
    "               pip install git+https://github.com/mahmoodlab/CONCH.git\n"
    "               huggingface-cli login   (or export HF_TOKEN=...)\n"
    "               or pass a local pytorch_model.bin via --model-id\n"
    "  PLIP       : pip install transformers   (open weights, no login)\n"
    "  BiomedCLIP : pip install open_clip_torch   (open weights, no login)\n"
    "Use --vlm-backend auto to try CONCH first and fall back automatically."
)


class VLMUnavailableError(RuntimeError):
    """A backend could not be loaded (missing package, gated weights, offline).

    Raised instead of SystemExit so ``load_vlm("auto")`` can catch it and try the
    next backend; the CLI turns it into a SystemExit with instructions when the
    user named a backend explicitly.
    """


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


# MỚI (P10-I7): the embedding space is fixed by the loader that chose the
# encode_image kwargs; it is never inferred from the post-encode policy.
def _check_space_policy(embedding_space: str | None, output_normalization: str) -> None:
    """Reject a MIL encoder whose output would be L2-normalized.

    L2 only rescales a pre-projection MIL vector; it does not move it into the
    contrastive space, so ``mil`` + ``l2`` is a relabelling attempt.
    """
    if embedding_space is not None and embedding_space not in KNOWN_SPACES:
        raise ValueError(f"Unknown embedding_space: {embedding_space!r}")
    if embedding_space == "mil" and output_normalization != "none":
        raise ValueError(
            "CONCH MIL features must keep output_normalization='none'; L2-normalizing a MIL "
            "vector does not make it contrastive (re-encode with embedding_space='contrastive')"
        )


class ClipProcessorImageTransform:
    """MỚI (P10-I12): picklable, introspectable PIL -> (C, H, W) for HF CLIP processors.

    Same call as the previous inline lambda, so pixels are unchanged. A
    module-level object can be sent to DataLoader workers under Windows spawn
    (the lambda could not be pickled) and exposes the processor's
    resize/crop/normalize configuration to ``describe_preprocess``.
    """

    _CONFIG_KEYS = ("do_resize", "size", "resample", "do_center_crop", "crop_size", "do_rescale",
                    "rescale_factor", "do_normalize", "image_mean", "image_std", "do_convert_rgb")

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, image: Any) -> Any:
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]

    def preprocess_config(self) -> dict[str, Any]:
        """Diagnostic snapshot of the image processor settings (never a hashed identity)."""
        image_processor = getattr(self.processor, "image_processor", self.processor)
        raw = image_processor.to_dict() if hasattr(image_processor, "to_dict") else {}
        config: dict[str, Any] = {"processor_class": type(image_processor).__name__}
        for key in self._CONFIG_KEYS:
            if key in raw:
                value = list(raw[key]) if isinstance(raw[key], tuple) else raw[key]
                config[key] = value if isinstance(value, (bool, int, float, str, list, dict, type(None))) else str(value)
        return config


@dataclass
class VLMEncoder:
    """Uniform wrapper over CONCH / PLIP / BiomedCLIP for text and image embedding."""

    name: str
    model: Any
    device: Any
    preprocess: Callable[[Any], Any]          # PIL.Image -> tensor (C, H, W)
    _tokenize: Callable[[list[str]], Any]     # list[str] -> tensor of token ids
    _encode_text: Callable[[Any], Any]
    _encode_image: Callable[[Any], Any]
    embedding_dim: int
    logit_scale: float
    fp16: bool = False
    model_id: str | None = None
    fallback_from: str | None = None          # set when 'auto' had to downgrade
    # SỬA (P10, FIX-N1): explicit post-encode normalization policy instead of an
    # unconditional L2 normalize. "l2" == legacy behaviour (contrastive spaces,
    # plip/biomedclip image rows); "none" keeps the encoder's raw output (CONCH
    # MIL pre-projection features must NOT be unit-normalized -- the caller
    # explicitly asked for proj_contrast=False, normalize=False).
    output_normalization: str = "l2"
    # MỚI (P10-I7): set by the loader ("contrastive" | "mil"); None only for
    # hand-built encoders. Immutable after construction, so flipping
    # output_normalization can never relabel a MIL encoder as contrastive.
    embedding_space: str | None = None

    def __post_init__(self) -> None:
        _check_space_policy(self.embedding_space, self.output_normalization)
        object.__setattr__(self, "_space_locked", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_space_locked", False):
            if name == "embedding_space":
                raise AttributeError("embedding_space is fixed by the loader and cannot be reassigned")
            if name == "output_normalization":
                _check_space_policy(self.embedding_space, value)
        super().__setattr__(name, value)

    @property
    def provenance(self) -> str:
        """Short traceable string recorded in .h5 attrs and the cohort report."""
        base = f"{self.name}:{self.model_id or 'default'}"
        return f"{base} (fallback from {self.fallback_from})" if self.fallback_from else base

    def encode_text(self, prompts: list[str]) -> np.ndarray:
        """Encode prompts into the contrastive space, L2-normalized (n, d)."""
        import torch

        if not prompts:
            raise ValueError("No prompts to encode")
        tokens = self._tokenize(list(prompts))
        if hasattr(tokens, "to"):
            tokens = tokens.to(self.device)
        with torch.inference_mode():
            embeddings = _to_tensor(self._encode_text(tokens))
        return _normalize_rows(embeddings.float().cpu().numpy().astype(np.float32))

    def encode_image_batch(self, pixel_values: Any) -> np.ndarray:
        """Encode a preprocessed image batch (B, C, H, W) -> (B, d).

        Post-normalization follows ``output_normalization``: "l2" unit-normalizes
        rows (legacy/contrastive behaviour), "none" returns the encoder output
        unchanged (raw MIL route). L2-normalizing a MIL feature does not move it
        into the contrastive space -- it only rescales it -- so raw output is the
        only honest value here.
        """
        import torch

        if self.output_normalization not in {"l2", "none"}:
            raise ValueError(f"Unknown output_normalization policy: {self.output_normalization!r}")
        pixel_values = pixel_values.to(self.device, non_blocking=True)
        if self.device.type == "cuda":
            pixel_values = pixel_values.to(memory_format=torch.channels_last)
            if self.fp16:
                pixel_values = pixel_values.half()
        with torch.inference_mode():
            embeddings = _to_tensor(self._encode_image(pixel_values))
        rows = embeddings.float().cpu().numpy().astype(np.float32)
        return _normalize_rows(rows) if self.output_normalization == "l2" else rows


def _to_tensor(output: Any) -> Any:
    """Unwrap whatever the encoder returned into a tensor (transformers 4/5, CONCH, open_clip)."""
    import torch

    if torch.is_tensor(output):
        return output
    for attribute in ("text_embeds", "image_embeds", "pooler_output"):
        value = getattr(output, attribute, None)
        if torch.is_tensor(value):
            return value
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise TypeError(f"Unexpected encoder output type: {type(output)!r}")


# --------------------------------------------------------------------------- CONCH


def load_conch(
    model_id: str | None = None,
    device: Any = None,
    fp16: bool = True,
    embedding_space: str = "contrastive",
) -> VLMEncoder:
    """Load CONCH. ``model_id`` may be ``hf_hub:MahmoodLab/conch`` or a local .bin path."""
    import torch

    try:
        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize
    except ImportError as exc:
        raise VLMUnavailableError(
            "the conch package is not installed "
            "(pip install git+https://github.com/mahmoodlab/CONCH.git)"
        ) from exc

    if embedding_space not in {"contrastive", "mil"}:
        raise ValueError(f"embedding_space must be 'contrastive' or 'mil', got {embedding_space!r}")

    device = _resolve(device)
    source = model_id or CONCH_HF_SOURCE
    kwargs: dict[str, Any] = {"device": str(device)}
    local_path = Path(source).expanduser()

    if local_path.exists():
        LOGGER.info("Loading CONCH from local checkpoint %s", local_path)
        args = (CONCH_MODEL_CFG, str(local_path))
    else:
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HUGGINGFACE_API_KEY")
        if token:
            kwargs["hf_auth_token"] = token
        LOGGER.info("Loading CONCH from %s (token supplied: %s)", source, bool(token))
        args = (CONCH_MODEL_CFG, source)

    try:
        model, preprocess = create_model_from_pretrained(*args, **kwargs)
    except TypeError:  # older signature without device=/hf_auth_token=
        try:
            model, preprocess = create_model_from_pretrained(*args)
        except Exception as exc:
            raise VLMUnavailableError(f"could not load CONCH weights from {source}: {exc}") from exc
    except Exception as exc:
        raise VLMUnavailableError(
            f"could not load CONCH weights from {source}: {type(exc).__name__}: {exc}"
        ) from exc

    model.eval().to(device)
    if fp16 and device.type == "cuda":
        model.half()

    tokenizer = get_tokenizer()
    if not hasattr(tokenizer, "batch_encode_plus"):
        # transformers>=5.0 removed batch_encode_plus from TokenizersBackend;
        # conch's custom_tokenizer.py still calls it internally. Forward
        # everything to the new tokenizer(...) call, which is the documented
        # v5 replacement (see transformers' own MIGRATION_GUIDE_V5.md).
        def _batch_encode_plus_shim(texts, *args, **kwargs):
            return tokenizer(texts, *args, **kwargs)

        tokenizer.batch_encode_plus = _batch_encode_plus_shim
        LOGGER.info("Patched CONCH tokenizer for transformers>=5.0 (batch_encode_plus shim)")
    encode_kwargs = CONCH_CONTRASTIVE_KWARGS if embedding_space == "contrastive" else CONCH_MIL_KWARGS

    encoder = VLMEncoder(
        name="conch",
        model=model,
        device=device,
        preprocess=preprocess,
        _tokenize=lambda prompts: tokenize(texts=list(prompts), tokenizer=tokenizer),
        _encode_text=model.encode_text,
        _encode_image=lambda pixel_values: model.encode_image(pixel_values, **encode_kwargs),
        embedding_dim=_infer_dim(model, default=512),
        logit_scale=_infer_logit_scale(model),
        fp16=fp16 and device.type == "cuda",
        model_id=source,
        # SỬA (P10, FIX-N1): contrastive space stays L2-normalized (== legacy);
        # MIL route keeps the raw pre-projection features the caller asked for.
        output_normalization="l2" if embedding_space == "contrastive" else "none",
        embedding_space=embedding_space,  # MỚI (P10-I7)
    )
    LOGGER.info(
        "CONCH ready on %s (dim=%d, logit_scale=%.2f, space=%s, fp16=%s)",
        device, encoder.embedding_dim, encoder.logit_scale, embedding_space, encoder.fp16,
    )
    return encoder


# --------------------------------------------------------------------------- PLIP


def load_plip(model_id: str | None = None, device: Any = None, fp16: bool = True) -> VLMEncoder:
    """Load PLIP (HuggingFace CLIP checkpoint) behind the same interface."""
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise VLMUnavailableError("transformers is not installed (pip install transformers)") from exc

    device = _resolve(device)
    source = model_id or PLIP_MODEL_ID
    try:
        model = CLIPModel.from_pretrained(source)
        processor = CLIPProcessor.from_pretrained(source)
    except Exception as exc:
        raise VLMUnavailableError(
            f"could not load PLIP weights from {source}: {type(exc).__name__}: {exc}"
        ) from exc

    model.eval().to(device)
    if fp16 and device.type == "cuda":
        model.half()

    encoder = VLMEncoder(
        name="plip",
        model=model,
        device=device,
        # SỬA (P10-I12): same processor call as the former lambda, now picklable/introspectable.
        preprocess=ClipProcessorImageTransform(processor),
        _tokenize=lambda prompts: processor(
            text=list(prompts), return_tensors="pt", padding=True, truncation=True, max_length=77
        ),
        _encode_text=lambda tokens: model.get_text_features(**tokens),
        _encode_image=lambda pixel_values: model.get_image_features(pixel_values=pixel_values),
        embedding_dim=int(model.config.projection_dim),
        logit_scale=_infer_logit_scale(model),
        fp16=fp16 and device.type == "cuda",
        model_id=source,
        embedding_space="contrastive",  # MỚI (P10-I7)
    )
    LOGGER.info("PLIP ready on %s (dim=%d, logit_scale=%.2f)", device, encoder.embedding_dim, encoder.logit_scale)
    return encoder


# --------------------------------------------------------------------------- BiomedCLIP


def load_biomedclip(model_id: str | None = None, device: Any = None, fp16: bool = True) -> VLMEncoder:
    """Load BiomedCLIP through ``open_clip``.

    Two differences from CLIP that silently break naive ports: the tokenizer needs
    ``context_length=256`` (PubMedBERT, not the 77-token CLIP text encoder), and
    ``open_clip.encode_*`` returns un-normalized embeddings.
    """
    try:
        from open_clip import create_model_from_pretrained, get_tokenizer
    except ImportError as exc:
        raise VLMUnavailableError("open_clip is not installed (pip install open_clip_torch)") from exc

    device = _resolve(device)
    source = model_id or BIOMEDCLIP_MODEL_ID
    try:
        model, preprocess = create_model_from_pretrained(source)
        tokenizer = get_tokenizer(source)
    except Exception as exc:
        raise VLMUnavailableError(
            f"could not load BiomedCLIP weights from {source}: {type(exc).__name__}: {exc}"
        ) from exc

    model.eval().to(device)
    if fp16 and device.type == "cuda":
        model.half()

    encoder = VLMEncoder(
        name="biomedclip",
        model=model,
        device=device,
        preprocess=preprocess,
        _tokenize=lambda prompts: tokenizer(list(prompts), context_length=BIOMEDCLIP_CONTEXT_LENGTH),
        _encode_text=model.encode_text,
        _encode_image=model.encode_image,
        embedding_dim=_infer_dim(model, default=512),
        logit_scale=_infer_logit_scale(model),
        fp16=fp16 and device.type == "cuda",
        model_id=source,
        embedding_space="contrastive",  # MỚI (P10-I7)
    )
    LOGGER.info(
        "BiomedCLIP ready on %s (dim=%d, logit_scale=%.2f, context_length=%d)",
        device, encoder.embedding_dim, encoder.logit_scale, BIOMEDCLIP_CONTEXT_LENGTH,
    )
    return encoder


# --------------------------------------------------------------------------- dispatch


_LOADERS: dict[str, Callable[..., VLMEncoder]] = {
    "conch": load_conch,
    "plip": load_plip,
    "biomedclip": load_biomedclip,
}


def load_vlm(
    backend: str = "auto",
    model_id: str | None = None,
    device: Any = None,
    fp16: bool = True,
    fallback_order: tuple[str, ...] = AUTO_ORDER,
    **kwargs: Any,
) -> VLMEncoder:
    """Load a VLM. ``auto`` tries CONCH, then PLIP, then BiomedCLIP.

    ``model_id`` is only applied to the backend the user actually named; in auto
    mode each backend uses its own default checkpoint (a CONCH checkpoint path
    would be meaningless for PLIP).

    Inspect ``encoder.name`` / ``encoder.fallback_from`` / ``encoder.provenance``
    to see what really loaded -- the pipeline records all three.
    """
    backend = (backend or "auto").lower()
    if backend not in set(BACKENDS) | {"auto"}:
        raise ValueError(f"Unsupported VLM backend '{backend}' (expected auto, {', '.join(BACKENDS)})")

    if backend != "auto":
        loader = _LOADERS[backend]
        extra = kwargs if backend == "conch" else {}
        try:
            return loader(model_id, device=device, fp16=fp16, **extra)
        except VLMUnavailableError as exc:
            raise SystemExit(f"{backend} is unavailable: {exc}\n\n{SETUP_HINT}") from exc

    failures: list[str] = []
    for candidate in fallback_order:
        loader = _LOADERS.get(candidate)
        if loader is None:
            continue
        extra = kwargs if candidate == "conch" else {}
        try:
            encoder = loader(None, device=device, fp16=fp16, **extra)
        except VLMUnavailableError as exc:
            failures.append(f"{candidate}: {exc}")
            LOGGER.warning("%s unavailable (%s); trying the next backend", candidate, exc)
            continue

        if failures:
            encoder.fallback_from = " | ".join(failures)
            LOGGER.warning(
                "Using %s instead of %s. Embedding spaces are NOT interchangeable: features "
                "extracted with one backend cannot be scored against another's text tower.",
                candidate, fallback_order[0],
            )
        return encoder

    raise SystemExit("No VLM backend could be loaded:\n  " + "\n  ".join(failures) + f"\n\n{SETUP_HINT}")


# --------------------------------------------------------------------------- helpers


def _resolve(device: Any) -> Any:
    import torch

    if device is not None:
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _infer_logit_scale(model: Any, default: float = 100.0) -> float:
    """Use the model's learned temperature instead of a hardcoded 100."""
    import torch

    scale = getattr(model, "logit_scale", None)
    if scale is None:
        return default
    try:
        with torch.inference_mode():
            value = float(scale.exp().item()) if torch.is_tensor(scale) else float(scale)
    except (AttributeError, RuntimeError, TypeError):
        return default
    return value if np.isfinite(value) and value > 0 else default


def _infer_dim(model: Any, default: int = 512) -> int:
    for attribute in ("embed_dim", "embedding_dim", "text_embed_dim"):
        value = getattr(model, attribute, None)
        if isinstance(value, int) and value > 0:
            return value
    config = getattr(model, "config", None)
    for attribute in ("projection_dim", "embed_dim"):
        value = getattr(config, attribute, None)
        if isinstance(value, int) and value > 0:
            return value
    text_projection = getattr(model, "text_projection", None)
    shape = getattr(text_projection, "shape", None)
    if shape is not None and len(shape) == 2:
        return int(shape[1])
    return default

# --------------------------------------------------------------------------- compatibility guard


UNKNOWN_ENCODER = "unknown"


def parse_backend_name(encoder_id: str | None) -> str:
    """Extract the backend name from an ``encoder`` attribute written by 04/07c.

    Values look like ``conch:hf_hub:MahmoodLab/conch:contrastive`` or
    ``resnet50-imagenet``; anything unrecognised becomes ``unknown``.
    """
    if not encoder_id:
        return UNKNOWN_ENCODER
    head = str(encoder_id).strip().lower().split(":", 1)[0]
    if head in BACKENDS:
        return head
    if head.startswith("resnet"):
        return "resnet"
    return UNKNOWN_ENCODER


# MỚI (P10, FIX-C1): CONCH ViT-B-16 returns 512-d features under BOTH routes,
# so dimensions alone cannot distinguish the spaces -- "contrastive" shares an
# embedding space with the text tower; "mil" is the pre-projection space.
KNOWN_SPACES = ("contrastive", "mil")


def parse_encoder_id(encoder_id: str | None) -> dict[str, str | None]:
    """Fully parse an ``encoder`` attribute into {'backend', 'model_id', 'space'}.

    Format written by 04/04b: ``<backend>:<model_id>:<space>``; the space token
    is recognised only when it is the LAST colon-separated field. Legacy values
    like ``resnet50-imagenet`` or ``conch:hf_hub:MahmoodLab/conch`` (no space
    suffix) parse with ``space=None`` -- "same dimension, unknown space" must
    NEVER be treated as contrastive-compatible.

    ``parse_backend_name`` above is unchanged; this is the additive strict form.
    """
    if not encoder_id:
        return {"backend": UNKNOWN_ENCODER, "model_id": None, "space": None}
    text = str(encoder_id).strip()
    space: str | None = None
    head, sep, tail = text.rpartition(":")
    if sep and tail.lower() in KNOWN_SPACES:
        space = tail.lower()
        text = head
    _backend_token, has_model, model_id = text.partition(":")
    return {
        "backend": parse_backend_name(text),  # unchanged legacy rule (first ":" head)
        "model_id": (model_id or None) if has_model else None,
        "space": space,
    }


def _checkpoint_key(model_id: str | None) -> str:
    """MỚI (P10-I6): checkpoint token of a parsed encoder id, without the
    ``(fallback from ...)`` annotation that ``VLMEncoder.provenance`` appends
    (why a backend loaded is not which weights it loaded)."""
    if not model_id:
        return UNKNOWN_ENCODER
    return str(model_id).split(" (fallback from ", 1)[0].strip() or UNKNOWN_ENCODER


class EncoderMismatchError(RuntimeError):
    """Features and text tower come from different models.

    CONCH, PLIP and BiomedCLIP all produce 512-d embeddings, so a dimension check
    cannot catch this: scoring CONCH features against a PLIP text tower yields
    plausible-looking numbers that mean nothing. The encoder that produced each
    .h5 is therefore recorded and compared.
    """


def check_feature_compatibility(
    feature_encoders: dict[str, str | None],
    backend: str,
    allow_mismatch: bool = False,
    assume_encoder: str | None = None,
    require_space: str | None = "contrastive",
    text_model_id: str | None = None,
) -> dict[str, Any]:
    """Verify every feature file was produced by ``backend``'s image tower.

    ``feature_encoders`` maps slide_id -> the ``encoder`` attribute of its .h5
    (None when the file predates provenance tracking, e.g. third-party exports).

    Raises EncoderMismatchError unless ``allow_mismatch``; unknown provenance can
    be resolved by the caller passing ``assume_encoder`` as a FULL id
    ``<backend>:<model_id>:<space>`` (a bare backend name proves no space).

    SỬA (P10, FIX-C2): a backend match is NOT enough. CONCH produces 512-d
    vectors in two different spaces; only ``space == require_space`` may be
    dotted against the text tower. ``mil`` or space-less legacy ids are treated
    as incompatible for text-dot consumption (re-extract with 04b instead of
    L2-normalizing a MIL vector and calling it contrastive).

    SỬA (P10-I6): when ``require_space`` is set, the cohort must also come from
    ONE checkpoint (``model_id`` token), and from the text tower's checkpoint
    when ``text_model_id`` is given; equal backend + space with other weights
    is still another embedding space. Strings are compared, so the same blob
    named once by hub id and once by local path is refused (override
    deliberately, or re-extract with one locator).
    """
    resolved = {
        slide_id: (parse_backend_name(assume_encoder) if (not value and assume_encoder) else parse_backend_name(value))
        for slide_id, value in feature_encoders.items()
    }
    # MỚI: full id parse (additive) -- space-aware checks below.
    resolved_full = {
        slide_id: (parse_encoder_id(assume_encoder) if (not value and assume_encoder) else parse_encoder_id(value))
        for slide_id, value in feature_encoders.items()
    }
    found = sorted(set(resolved.values()))
    status: dict[str, Any] = {
        "text_backend": backend,
        "feature_encoders": found,
        "assumed_encoder": assume_encoder,
        "n_unknown": sum(1 for value in resolved.values() if value == UNKNOWN_ENCODER),
        "compatible": True,
        "override": False,
        # MỚI (additive status keys; legacy readers unaffected):
        "require_space": require_space,
        "spaces": sorted({str(info["space"]) for info in resolved_full.values()}),
        "n_unknown_space": sum(
            1
            for sid, value in resolved.items()
            if value == backend and resolved_full[sid]["space"] is None
        ),
    }

    problems: list[str] = []
    mismatched = sorted({value for value in found if value not in {backend, UNKNOWN_ENCODER}})
    if mismatched:
        problems.append(
            f"features were produced by {mismatched} but the prompts are encoded by '{backend}'. "
            "These spaces are NOT comparable even though the dimensions match."
        )
    if status["n_unknown"]:
        # SỬA (P10-I5): advise the form that can pass the space check below.
        problems.append(
            f"{status['n_unknown']} feature file(s) carry no 'encoder' attribute, so their space "
            "cannot be verified. Re-extract with 04_extract_features.py, or pass "
            "--assume-encoder <backend>:<model_id>:<space> (the full id 04/04b write, e.g. "
            "conch:hf_hub:MahmoodLab/conch:contrastive) if you are certain which model produced "
            "them; a bare backend name cannot prove the embedding space."
        )

    if require_space is not None:
        wrong_space = sorted(
            {
                str(resolved_full[sid]["space"])
                for sid, value in resolved.items()
                if value == backend
                and resolved_full[sid]["space"] is not None
                and resolved_full[sid]["space"] != require_space
            }
        )
        if wrong_space:
            problems.append(
                f"feature encoder space(s) {wrong_space} do not satisfy require_space='{require_space}'. "
                "Same-backend/same-dimension is NOT the same embedding space: CONCH 'mil' features are "
                "pre-projection and CANNOT be scored against the text tower. Re-encode pixels under the "
                f"'{require_space}' route (04/04b); do NOT L2-normalize a MIL vector and relabel it."
            )
        if status["n_unknown_space"]:
            problems.append(
                f"{status['n_unknown_space']} feature file(s) name the right backend but carry no "
                f"embedding-space suffix (a bare --assume-encoder <backend> has none either), so it "
                f"cannot be proven they live in the '{require_space}' space. Re-extract with 04/04b "
                "(writes '<backend>:<model_id>:<space>'), pass --assume-encoder with that full id, or "
                "override deliberately."
            )
        # MỚI (P10-I6): one checkpoint per text-dot cohort, matching the text tower when known.
        checkpoints = sorted(
            {_checkpoint_key(resolved_full[sid]["model_id"]) for sid, value in resolved.items() if value == backend}
        )
        status["model_ids"] = checkpoints
        status["text_model_id"] = _checkpoint_key(text_model_id) if text_model_id is not None else None
        if len(checkpoints) > 1:
            problems.append(
                f"feature files come from {len(checkpoints)} different checkpoints {checkpoints}; a text "
                "tower can only score features of its own checkpoint. Re-extract the cohort with ONE checkpoint."
            )
        if status["text_model_id"] is not None and any(c != status["text_model_id"] for c in checkpoints):
            problems.append(
                f"features were produced by checkpoint(s) {checkpoints} but the text tower is "
                f"'{status['text_model_id']}'; the same backend name does not prove the same weights."
            )

    if problems:
        status["compatible"] = False
        status["problems"] = problems
        message = (
            "Feature/text encoder mismatch:\n  - "
            + "\n  - ".join(problems)
            + "\nFix: extract features and score prompts with the SAME backend, e.g.\n"
            f"  python scripts/04_extract_features.py --backbone {backend} --feature-dir data/features_{backend}\n"
            f"  python scripts/07c_vlm_prompt_scoring.py --feature-dir data/features_{backend} --vlm-backend {backend}\n"
            "Or rerun with --score-mode knn (no text tower involved), or "
            "--allow-encoder-mismatch to override deliberately."
        )
        if not allow_mismatch:
            raise EncoderMismatchError(message)
        status["override"] = True
        LOGGER.warning("Encoder mismatch overridden by --allow-encoder-mismatch: %s", "; ".join(problems))

    return status