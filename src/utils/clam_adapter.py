# MỚI (P10): optional, explicitly-gated CLAM-style CONCH encoder adapter.
"""Optional CLAM-style adapter for the CONCH image tower (opt-in only).

What CLAM does (reference: https://github.com/mahmoodlab/CLAM, an unversioned
"CLAM-master" snapshot, GPL-3.0 license -- pattern borrowed, no code copied):

* ``models/builder.py::get_encoder('conch_v1')`` loads ``conch_ViT-B-16`` from a
  LOCAL checkpoint path, then *re-binds* ``model.forward = partial(
  model.encode_image, proj_contrast=False, normalize=False)`` -- i.e. calling
  ``model(batch)`` in CLAM silently yields the MIL (pre-projection) route.
* ``utils/transform_utils.py::get_eval_transforms`` builds ``Resize(target) ->
  ToTensor -> Normalize(OPENAI_MEAN, OPENAI_STD)``.
* ``dataset_modules/dataset_h5.py::Whole_Slide_Bag_FP`` + ``extract_features_fp.py``
  implement the coords-only bag -> read_region -> batch -> append-h5 loop.

Why an adapter at all
---------------------
Prompt scoring (07c/07d) needs the CONTRASTIVE route (proj_contrast=True,
normalize=True) with the checkpoint's OWN preprocess; calling ``model(batch)``
after CLAM's binding would silently produce MIL features. This adapter makes
the kwargs explicit at the call site and requires:

1. explicit enablement (``enabled=True`` -- no default activation),
2. a LOCAL checkpoint file (no remote download, no trust_remote_code),
3. the expected SHA-256 of that checkpoint (SỬA P10-I8: required, fail-closed),
4. an explicit preprocess policy whose canonical fingerprint must equal the
   expected one (SỬA P10-I8: required, fail-closed), recorded in provenance.

The returned object is the standard :class:`src.utils.vlm.VLMEncoder`, so the
existing writers (04/04b) consume it without modification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils import vlm
from src.utils.encoder_inventory import canonical_preprocess_identity, checkpoint_info, describe_preprocess

# Pattern provenance (recorded, no code copied):
CLAM_REFERENCE = {
    # SỬA (bàn giao 2026-11-29): upstream công khai thay cho thư mục snapshot trên máy dev.
    "repo": "https://github.com/mahmoodlab/CLAM",
    "license": "GPL-3.0 (LICENSE.md)",
    "files": [
        "models/builder.py",
        "dataset_modules/dataset_h5.py",
        "extract_features_fp.py",
        "utils/file_utils.py",
        "utils/transform_utils.py",
        "utils/constants.py",
    ],
    "notes": (
        "conch_v1 = local checkpoint + forward bound to "
        "encode_image(proj_contrast=False, normalize=False); "
        "eval transforms use OpenAI CLIP mean/std."
    ),
    # MỚI (P10-I14): the reference is an unversioned "CLAM-master" snapshot (no
    # commit id). File digests below are the 16-hex SHA-256 prefixes recorded by
    # the independent review run_20261021T021521Z_b4760ea9; the folder was absent
    # on 2026-10-24, so full digests could not be re-measured.
    "version": "unversioned CLAM-master snapshot",
    "sha256_prefix16": {
        "models/builder.py": "a1105f36968c9fa0",
        "utils/transform_utils.py": "333575f798daa0d5",
        "utils/constants.py": "587bfd075dc7e428",
        "dataset_modules/dataset_h5.py": "cd5418a00a064da9",
        "extract_features_fp.py": "d2a64b722adc5790",
        "utils/file_utils.py": "a808d284dbd1464f",
    },
}

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")

# CLAM utils/constants.py: OPENAI CLIP normalization (values documented in CLAM).
CLAM_OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLAM_OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


class ClamAdapterError(RuntimeError):
    """Configuration/verification failure for the CLAM adapter."""


@dataclass(frozen=True)
class ClamEncodeConfig:
    """Explicit configuration for the CLAM-style CONCH adapter.

    Attributes:
        checkpoint_path: LOCAL .bin checkpoint (never a hub id).
        embedding_space: "mil" (pre-projection, CLAM default) or "contrastive"
            (shared with the text tower). Independent of normalize policy --
            both are set explicitly from this value.
        target_img_size: checkerboard default 224 (CLAM; CONCH v1 native).
        preprocess_policy: "loader" = use the preprocess returned by the CONCH
            loader; "clam_eval" = CLAM get_eval_transforms equivalent
            (Resize(target) -> ToTensor -> Normalize(OPENAI mean/std)).
        expected_sha256: SHA-256 of the checkpoint file; REQUIRED to load
            (SỬA P10-I8: was optional, so any local file was accepted).
        expected_preprocess_sha256: canonical fingerprint
            (``encoder_inventory.canonical_preprocess_identity``) of the
            transform the chosen policy yields; REQUIRED to load (MỚI P10-I8).
    """

    checkpoint_path: str
    embedding_space: str = "mil"
    target_img_size: int = 224
    preprocess_policy: str = "loader"
    expected_sha256: str | None = None
    expected_preprocess_sha256: str | None = None

    def validate(self) -> None:
        if self.embedding_space not in {"mil", "contrastive"}:
            raise ClamAdapterError(f"embedding_space must be 'mil' or 'contrastive', got {self.embedding_space!r}")
        if self.preprocess_policy not in {"loader", "clam_eval"}:
            raise ClamAdapterError(f"preprocess_policy must be 'loader' or 'clam_eval', got {self.preprocess_policy!r}")
        if self.target_img_size <= 0:
            raise ClamAdapterError("target_img_size must be positive")


def _clam_eval_transform(target_img_size: int) -> Any:
    """CLAM get_eval_transforms equivalent (Resize -> ToTensor -> Normalize).

    Re-implemented with torchvision primitives; CLAM used only as documented
    reference (GPL-3.0 provenance above). This is intentionally distinct from
    the loader's own preprocess -- the chosen policy is recorded, never assumed
    identical.
    """
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(target_img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(CLAM_OPENAI_MEAN), std=list(CLAM_OPENAI_STD)),
        ]
    )


def load_clam_conch_encoder(
    config: ClamEncodeConfig,
    *,
    enabled: bool,
    device: Any = None,
    fp16: bool = True,
) -> tuple["vlm.VLMEncoder", dict[str, Any]]:
    """Load CONCH through the CLAM-style adapter. Fails closed.

    Unlike CLAM's builder, the returned encoder NEVER relies on a re-bound
    ``model.forward``; image encoding always calls ``model.encode_image`` with
    explicit ``proj_contrast``/``normalize`` kwargs derived from
    ``config.embedding_space``.

    Returns ``(encoder, inventory)`` where inventory captures checkpoint hash,
    preprocess description (of the transform actually used), and provenance.
    """
    if not enabled:
        raise ClamAdapterError(
            "CLAM adapter is opt-in: pass enabled=True with an explicit ClamEncodeConfig. "
            "It must never be activated implicitly by config defaults."
        )
    config.validate()

    checkpoint = Path(config.checkpoint_path).expanduser()
    if not checkpoint.exists():
        raise ClamAdapterError(f"checkpoint not found (local file required): {checkpoint}")

    # SỬA (P10-I8): both expectations are mandatory -- an enabled adapter never
    # loads weights or preprocessing that nobody pinned in advance.
    expected = {name: (getattr(config, name) or "").strip().lower()
                for name in ("expected_sha256", "expected_preprocess_sha256")}
    for name, value in expected.items():
        if not _SHA256_HEX.fullmatch(value):
            raise ClamAdapterError(
                f"{name} is required (64 hex chars) when the adapter is enabled -- refusing to load "
                "unverified weights/preprocessing"
            )

    info = checkpoint_info(checkpoint)
    if info["sha256"] != expected["expected_sha256"]:
        raise ClamAdapterError(
            "checkpoint SHA-256 mismatch: expected "
            f"{config.expected_sha256}, got {info['sha256']} -- refusing to load unverified weights"
        )

    # image/tower load stays in src.utils.vlm (no trust_remote_code, local path).
    encoder = vlm.load_conch(model_id=str(checkpoint), device=device, fp16=fp16, embedding_space=config.embedding_space)

    if config.preprocess_policy == "clam_eval":
        encoder.preprocess = _clam_eval_transform(config.target_img_size)

    canonical = canonical_preprocess_identity(encoder.preprocess)
    if not canonical["certified"]:
        raise ClamAdapterError("preprocess cannot be certified (unresolved transform step) -- refusing to encode")
    if canonical["sha256"] != expected["expected_preprocess_sha256"]:
        raise ClamAdapterError(
            "preprocess fingerprint mismatch: expected "
            f"{config.expected_preprocess_sha256}, got {canonical['sha256']} (policy {config.preprocess_policy!r})"
        )

    preprocess_record = describe_preprocess(encoder.preprocess)
    inventory: dict[str, Any] = {
        "adapter": "clam_adapter.load_clam_conch_encoder",
        "enabled_explicitly": True,
        "checkpoint": info,
        "checkpoint_verified": True,  # MỚI (P10-I8)
        "embedding_space": config.embedding_space,
        "forward_binding": "none -- encode_image called with explicit kwargs at the call site",
        "preprocess_policy": config.preprocess_policy,
        "preprocess_actual": preprocess_record,
        "preprocess_canonical_sha256": canonical["sha256"],  # MỚI (P10-I8)
        "preprocess_verified": True,  # MỚI (P10-I8)
        "embedding_dim_probed": None,  # SỬA: to be overwritten by probe_encoder result in the caller
        "clam_reference": CLAM_REFERENCE,
    }
    return encoder, inventory
