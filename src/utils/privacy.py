"""De-identification and cloud-egress guard for the pathology pipeline.

Design rules (HIPAA/GDPR-minded, defense in depth):

1. Images NEVER leave the machine. Only numeric aggregates and pseudonymized
   identifiers may be sent to a cloud LLM (Gemini / OpenAI / Anthropic / HF API).
2. Identifiers are pseudonymized with a salted HMAC-SHA256 (keyed hash), not a
   plain hash -- a plain hash of a short MRN is trivially brute-forceable.
3. Free text is scrubbed with regex detectors (emails, phones, MRN-like ids,
   dates, file paths, URLs, long digit runs) before egress.
4. Payloads sent to a cloud backend go through an ALLOWLIST of keys
   (`sanitize_payload`), not a denylist, so a new field added upstream cannot
   silently leak.
5. Every egress is logged into a privacy manifest (what was sent, how many
   redactions, sha256 of the exact bytes) so the run is auditable.

Nothing here raises on normal input; `sanitize_text` always returns a string.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import random
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

LOGGER = logging.getLogger("privacy")

SALT_ENV_VAR = "PIPELINE_PSEUDONYM_SALT"
SALT_FILE_NAME = ".pseudonym_salt"
_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]  # MỚI (QA/SEC 2026-11-28, SEC-07): default salt root

# Backends that send data off this machine.
CLOUD_BACKENDS = frozenset({"gemini", "openai", "anthropic", "hf_api"})
# Backends that run entirely on local hardware.
LOCAL_BACKENDS = frozenset({"ollama", "hf_local"})

# Keys that are safe to forward to a cloud LLM: aggregate statistics only.
DEFAULT_ALLOWED_KEYS = frozenset(
    {
        # report sections (containers)
        "anomaly",
        "clustering",
        "evaluation",
        "aggregates",
        "vlm",
        # aggregate values
        "n_patients",
        "n_slides",
        "n_clusters",
        "num_patches",
        "cluster",
        "cluster_id",
        "cluster_sizes",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "anomaly_mean",
        "anomaly_max",
        "anomaly_std",
        "anomaly_ratio",
        "anomaly_mean_by_cluster",
        "anomaly_ratio_by_cluster",
        "mean_score",
        "max_score",
        "min_score",
        "high_ratio",
        "stage_chi2_p_value",
        "grade_cluster_table_shape",
        "has_clinical_data",
        "clustering_metrics",
        "method",
        "model",
        "backend",
        "score_source",
        "vlm_backend",
        "subject_pseudo_id",
        "cluster_label",
        "metric",
        "value",
        "count",
        "ratio",
        "mean",
        "std",
        "median",
    }
)

# Keys whose *values* are identifiers -> pseudonymize instead of dropping.
DEFAULT_PSEUDONYM_KEYS = frozenset({"slide_id", "patient_id", "case_id", "subject_id", "sample_id"})

# Keys that must never be forwarded, even if they end up in the allowlist.
HARD_BLOCKED_KEYS = frozenset(
    {
        "wsi_path",
        "path",
        "patch_path",
        "file",
        "filename",
        "filepath",
        "image",
        "images",
        "pixel_values",
        "features",
        "embedding",
        "embeddings",
        "patient_name",
        "name",
        "dob",
        "birth_date",
        "mrn",
        "accession",
        "address",
        "phone",
        "email",
        "institution",
        "physician",
        "notes",
        "report_text",
    }
)

REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # MỚI (QA/SEC 2026-11-28, SEC-10): tifffile names the file in its object repr ("<tifffile.TiffFile 'x.ome.tif'>")
    # and shortens a long name with "…" in the middle, which slide_file below would cover only from the "…" on.
    ("tifffile_repr", re.compile(r"<tifffile\.(\w+) (?:'(?:[^'\\\r\n]|\\.)*'|\"(?:[^\"\\\r\n]|\\.)*\")>"),
     r"<tifffile.\1 [SLIDE_FILE]>"),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    ("url", re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE), "[URL]"),
    # Windows and POSIX paths (leaks usernames, institution shares, slide names).
    # MỚI (QA/SEC 2026-11-28, SEC-06): a quoted drive path may contain spaces (error messages quote it), and a drive
    # path may be written with "/" -- both used to pass through (or be masked only up to the first space).
    ("quoted_path", re.compile(r"(?<=['\"])[A-Za-z]:[\\/][^'\"\r\n]*(?=['\"])"), "[PATH]"),
    ("win_path", re.compile(r"\b[A-Za-z]:\\[^\s\"'<>|]+"), "[PATH]"),
    ("win_path_fwd", re.compile(r"\b[A-Za-z]:/[^\s\"'<>|]+"), "[PATH]"),  # MỚI (SEC-06)
    ("unc_path", re.compile(r"\\\\[^\s\"'<>|]+"), "[PATH]"),
    ("posix_path", re.compile(r"(?<![\w.])/(?:home|Users|mnt|media|data|var|srv)/[^\s\"'<>|,;)]+"), "[PATH]"),
    # SỬA (QA/SEC 2026-11-28, SEC-06): whole multi-dot names (x.ome.tif) and every WSI extension the pipeline reads
    # or imports (.btf .qptiff .bif .isyntax .svslide were missing).
    ("slide_file", re.compile(r"\b[\w.-]+\.(?:svs|ndpi|mrxs|tiff?|btf|qptiff|bif|scn|vms|vmu|czi|dcm|isyntax|svslide)\b",
                              re.IGNORECASE), "[SLIDE_FILE]"),
    ("mrn", re.compile(r"\b(?:MRN|mrn|Patient\s*ID|PatientID|Accession)\s*[:#]?\s*[A-Za-z0-9-]{4,}"), "[ID]"),
    # TCGA-style barcodes are re-identifiable against public metadata.
    ("tcga_barcode", re.compile(r"\bTCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-[A-Z0-9]+)*\b"), "[BARCODE]"),
    ("date_iso", re.compile(r"\b(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])\b"), "[DATE]"),
    ("date_dmy", re.compile(r"\b(?:0?[1-9]|[12]\d|3[01])[-/](?:0?[1-9]|1[0-2])[-/](?:19|20)\d{2}\b"), "[DATE]"),
    ("phone", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}(?!\d)"), "[PHONE]"),
    ("long_digits", re.compile(r"(?<![\d.])\d{7,}(?![\d.])"), "[NUM]"),
)


@dataclass
class PrivacyPolicy:
    """Egress policy. Defaults are the safe ones: local only, nothing leaves."""

    allow_cloud: bool = False
    redact_text: bool = True
    pseudonymize_ids: bool = True
    allowed_keys: frozenset[str] = DEFAULT_ALLOWED_KEYS
    pseudonym_keys: frozenset[str] = DEFAULT_PSEUDONYM_KEYS
    max_prompt_chars: int = 20000
    audit_path: Path | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> "PrivacyPolicy":
        cfg = ((config or {}).get("privacy") or {}) if isinstance(config, dict) else {}
        extra_allowed = set(cfg.get("extra_allowed_keys") or [])
        audit = cfg.get("audit_path")
        return cls(
            allow_cloud=bool(cfg.get("allow_cloud", False)),
            redact_text=bool(cfg.get("redact_text", True)),
            pseudonymize_ids=bool(cfg.get("pseudonymize_ids", True)),
            allowed_keys=frozenset(DEFAULT_ALLOWED_KEYS | extra_allowed),
            pseudonym_keys=frozenset(cfg.get("pseudonym_keys") or DEFAULT_PSEUDONYM_KEYS),
            max_prompt_chars=int(cfg.get("max_prompt_chars", 20000)),
            audit_path=Path(audit).expanduser() if audit else None,
        )


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def is_cloud_backend(backend: str | None) -> bool:
    return str(backend or "").lower() in CLOUD_BACKENDS


def get_salt(workspace_root: str | Path | None = None) -> bytes:
    """Return the pseudonymization key.

    Order: ``$PIPELINE_PSEUDONYM_SALT`` -> ``<workspace>/.pseudonym_salt``
    (created with 0600 on first use). Keeping the salt stable is what makes
    pseudonyms joinable across pipeline stages; keeping it secret is what keeps
    them from being reversed by brute force.

    # SỬA (QA/SEC 2026-11-28, SEC-07): without ``workspace_root`` the workspace is
    this repository's root, never the current directory. "." made every caller
    without an explicit salt (00b, 04, 04b, bank_sampling) create a new
    ``.pseudonym_salt`` in the CWD of a CLI started elsewhere, so its aliases
    no longer matched the GUI/ledger aliases of the workspace.
    """
    env_salt = os.getenv(SALT_ENV_VAR)
    if env_salt:
        return env_salt.encode("utf-8")

    root = Path(workspace_root).expanduser().resolve() if workspace_root else _WORKSPACE_ROOT
    salt_file = root / SALT_FILE_NAME
    if salt_file.exists():
        value = salt_file.read_text(encoding="utf-8").strip()
        if value:
            return value.encode("utf-8")

    value = secrets.token_hex(32)
    try:
        salt_file.parent.mkdir(parents=True, exist_ok=True)
        salt_file.write_text(value, encoding="utf-8")
        os.chmod(salt_file, 0o600)
        LOGGER.info("Created a new pseudonymization salt at %s (keep it out of version control)", salt_file)
    except OSError as exc:
        LOGGER.warning("Could not persist pseudonymization salt (%s); pseudonyms will not be stable across runs", exc)
    return value.encode("utf-8")


def pseudonymize(value: Any, salt: bytes | None = None, prefix: str = "SUBJ", length: int = 10) -> str:
    """Keyed, stable, non-reversible pseudonym for an identifier."""
    key = salt if salt is not None else get_salt()
    digest = hmac.new(key, str(value).encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{prefix}-{digest[:length]}"


def sanitize_text(text: str, policy: PrivacyPolicy | None = None, salt: bytes | None = None) -> RedactionResult:
    """Scrub identifiers out of free text. Never raises."""
    policy = policy or PrivacyPolicy()
    if not isinstance(text, str) or not text:
        return RedactionResult(text="" if text is None else str(text))
    if not policy.redact_text:
        return RedactionResult(text=text)

    counts: dict[str, int] = {}
    cleaned = text
    for name, pattern, replacement in REDACTION_PATTERNS:
        cleaned, n = pattern.subn(replacement, cleaned)
        if n:
            counts[name] = counts.get(name, 0) + n

    if policy.max_prompt_chars and len(cleaned) > policy.max_prompt_chars:
        cleaned = cleaned[: policy.max_prompt_chars] + "\n[TRUNCATED]"
        counts["truncated"] = 1
    return RedactionResult(text=cleaned, counts=counts)


def sanitize_payload(
    payload: Any,
    policy: PrivacyPolicy | None = None,
    salt: bytes | None = None,
    _depth: int = 0,
) -> Any:
    """Allowlist-filter a nested structure destined for a cloud LLM.

    dict  -> keep only ``policy.allowed_keys``; pseudonymize ``pseudonym_keys``;
             drop everything else (including anything in HARD_BLOCKED_KEYS).
    list  -> element-wise.
    str   -> redacted.
    other -> passed through (numbers, bools, None).
    """
    policy = policy or PrivacyPolicy()
    if _depth > 8:
        return None

    if isinstance(payload, dict):
        clean: dict[str, Any] = {}
        for raw_key, value in payload.items():
            key = str(raw_key)
            lowered = key.lower()
            if lowered in HARD_BLOCKED_KEYS:
                continue
            if lowered in policy.pseudonym_keys:
                if policy.pseudonymize_ids:
                    clean[key] = pseudonymize(value, salt=salt)
                continue
            if key not in policy.allowed_keys and lowered not in policy.allowed_keys:
                continue
            clean[key] = sanitize_payload(value, policy, salt, _depth + 1)
        return clean

    if isinstance(payload, (list, tuple)):
        return [sanitize_payload(item, policy, salt, _depth + 1) for item in payload]

    if isinstance(payload, str):
        return sanitize_text(payload, policy, salt).text

    return payload


def payload_fingerprint(payload: Any) -> str:
    """sha256 of the canonical JSON form -- proof of exactly what was sent."""
    try:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        blob = repr(payload)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def record_egress(
    audit_path: str | Path | None,
    backend: str,
    model: str | None,
    payload_hash: str,
    n_chars: int,
    redactions: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Append one egress event to a JSONL audit log and return the event."""
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "backend": backend,
        "model": model,
        "is_cloud": is_cloud_backend(backend),
        "payload_sha256": payload_hash,
        "payload_chars": int(n_chars),
        "redactions": dict(redactions or {}),
    }
    if audit_path:
        try:
            path = Path(audit_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError as exc:
            LOGGER.warning("Could not write privacy audit log to %s: %s", audit_path, exc)
    return event


def summarize_redactions(results: Iterable[RedactionResult]) -> dict[str, int]:
    total: dict[str, int] = {}
    for result in results:
        for key, value in result.counts.items():
            total[key] = total.get(key, 0) + value
    return total


# --------------------------------------------------------------------------- differential privacy (optional)
#
# Opt-in only: nothing in this module calls apply_gaussian_noise() unless a
# caller explicitly does so (see scripts/13_export_report.py's --dp-epsilon).
# Off by default, so default pipeline behavior is byte-identical to before
# this section was added.

DEFAULT_DP_DELTA = 1e-5

# Conservative default L2 sensitivities for fields that appear in
# sanitize_payload's allowlisted output. Ratios/means/scores are treated as
# living in a roughly [0, 1] (or comparably bounded) range, so one record
# entering/leaving the cohort is assumed to move them by at most this much;
# counts move by exactly 1 record. These are deliberately conservative
# placeholders, not a formally derived per-field sensitivity analysis --
# callers needing a tighter bound should pass `sensitivity_overrides`.
DEFAULT_DP_SENSITIVITIES: dict[str, float] = {
    "high_ratio": 1.0,
    "mean_score": 1.0,
    "max_score": 1.0,
    "min_score": 1.0,
    "mean": 1.0,
    "std": 1.0,
    "median": 1.0,
    "ratio": 1.0,
    "anomaly_mean": 1.0,
    "anomaly_max": 1.0,
    "anomaly_std": 1.0,
    "anomaly_ratio": 1.0,
    "silhouette": 2.0,          # silhouette lives in [-1, 1]
    "davies_bouldin": 5.0,      # unbounded in principle; conservative placeholder
    "calinski_harabasz": 50.0,  # unbounded, scale-dependent; conservative placeholder
    "n_patients": 1.0,
    "n_slides": 1.0,
    "n_clusters": 1.0,
    "num_patches": 1.0,
    "count": 1.0,
    "value": 1.0,
}


def gaussian_mechanism_sigma(sensitivity: float, epsilon: float, delta: float = DEFAULT_DP_DELTA) -> float:
    """Noise stddev for the Gaussian mechanism.

    sigma >= sensitivity * sqrt(2 * ln(1.25 / delta)) / epsilon
    """
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if sensitivity < 0:
        raise ValueError(f"sensitivity must be >= 0, got {sensitivity}")
    return float(sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon)


def apply_gaussian_noise(
    payload: Any,
    epsilon: float,
    delta: float = DEFAULT_DP_DELTA,
    sensitivity_overrides: dict[str, float] | None = None,
    seed: int | None = None,
) -> Any:
    """Add Gaussian-mechanism noise to numeric leaves of an already-sanitized payload.

    Operates on the ALREADY-allowlisted output of ``sanitize_payload``, so it
    never sees hard-blocked or unpseudonymized identifier fields. Numeric
    values whose key has no known/overridden sensitivity are passed through
    unchanged rather than guessing a sensitivity. Non-numeric values (str,
    None, bool) are passed through unchanged; ``bool`` is checked before
    ``int`` since ``bool`` is a subclass of ``int`` in Python.

    Raises ValueError (via gaussian_mechanism_sigma) for invalid
    epsilon/delta/sensitivity so callers can decide whether to fall back to
    sending exact aggregates.
    """
    sensitivities = dict(DEFAULT_DP_SENSITIVITIES)
    if sensitivity_overrides:
        sensitivities.update(sensitivity_overrides)
    rng = random.Random(seed)

    def _noise_value(key: str, value: float) -> float:
        sensitivity = sensitivities.get(key)
        if sensitivity is None:
            return value
        sigma = gaussian_mechanism_sigma(sensitivity, epsilon, delta)
        return float(value + rng.gauss(0.0, sigma))

    def _walk(node: Any, key_hint: str | None) -> Any:
        if isinstance(node, dict):
            return {k: _walk(v, str(k)) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [_walk(item, key_hint) for item in node]
        if isinstance(node, bool):
            return node
        if isinstance(node, (int, float)) and key_hint is not None:
            return _noise_value(key_hint, float(node))
        return node

    return _walk(payload, None)