"""# MỚI (P27): OFF delegation and a read-only, versioned sidecar contract.

This module implements no graph builder, GAT inference, training or consumer
activation. OFF calls the supplied original MIL function without data changes.
ON remains blocked. Validating a sidecar never certifies its scientific model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence, TypeVar

T = TypeVar('T')


class GatActivationBlocked(RuntimeError):
    """No verified ON implementation/consumer is activated in this contract."""


def dispatch_mil(legacy_pool: Callable[..., T], *args: Any, use_gat: bool = False,
                 engine: Literal['auto', 'python', 'cpp'] = 'auto', **kwargs: Any) -> T:
    """Delegate OFF verbatim; ON fails before calling MIL or importing GAT.

Engine selection is reserved for a future GAT implementation. It does not
replace the original MIL when OFF, and auto never changes the science profile.
The caller owns per-slide process isolation and resource admission.
"""
    if type(use_gat) is not bool or engine not in ('auto', 'python', 'cpp'):
        raise ValueError('INVALID_GAT_SELECTION')
    if use_gat:
        raise GatActivationBlocked('GAT_ON_BLOCKED: graph/model/reference/consumer gates required')
    return legacy_pool(*args, **kwargs)


@dataclass(frozen=True)
class GatExpectations:
    """Trusted generation-manifest fields; never derive these from the sidecar.

V1 covers a single-slide patch/tile graph only. Reference-bank, cross-slide and
bipartite graphs require a separate explicit domain contract. Hashes bind all
bytes; source row digests separately establish exact patch row alignment.
"""
    source_sha256: str
    sidecar_sha256: str
    source_generation: str
    ordered_rows_sha256: str
    graph_source: Literal['quadtree', 'hnsw']
    graph_sha256: str
    graph_generation: str
    weights_sha256: str
    config_sha256: str
    gat_generation: str


@dataclass(frozen=True)
class GatValidation:
    """Artifact acceptance only; not evidence of GAT/clinical correctness."""
    rows: int
    dim: int
    nodes: int
    max_read_rows: int
    payload_row_bytes: int
    scientific_profile: str = 'C'
    inference_verified: bool = False
    consumer_activated: bool = False


def validate_gat_sidecar(source: str | Path, sidecar: str | Path, *,
                         expected: GatExpectations, expected_identity: Mapping[str, str],
                         discovery_roots: Sequence[str | Path], temp_dir: str | Path,
                         chunk_rows: int = 1024, buffer_bytes: int = 16*1024**2,
                         salt: bytes | None = None) -> GatValidation:
    """Read bounded hyperslabs; reject stale sources, unsafe storage and row swaps.

Required datasets: gat_embedding float32[N,D], patch_id S100[N],
source_row_sha256 S64[N], source_patch_row int64[N], node_id int64[N].
Source remains canonical; its encoder identity is never overwritten by GAT.
The caller pins immutable generations and runs this API in a guarded process.
Buffer limits cover row payload/chunk decode, not total native RSS/metadata.
"""
    import hashlib
    import h5py
    import numpy as np
    from .artifact_transactions import file_sha256
    from .h5_contract import IDENTITY_KEYS, ValidationOptions, validate_h5

    def text(value: Any) -> str:
        if isinstance(value, (bytes, np.bytes_)):
            value = bytes(value).decode('utf-8', errors='strict')
        if not isinstance(value, str) or not value or '\0' in value or len(value.encode('utf-8')) > 4096:
            raise ValueError('GAT_INVALID_TEXT')
        return value

    def integer(value: Any) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError('GAT_INVALID_INTEGER')
        return int(value)

    def hex64(value: str) -> bool:
        return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)

    if type(chunk_rows) is not int or chunk_rows < 1 or type(buffer_bytes) is not int or buffer_bytes < 4096:
        raise ValueError('GAT_INVALID_BUDGET')
    if not isinstance(expected, GatExpectations) or expected.graph_source not in ('quadtree', 'hnsw'):
        raise ValueError('GAT_GRAPH_DOMAIN_REQUIRED')
    for field in ('source_sha256','sidecar_sha256','ordered_rows_sha256',
                  'graph_sha256','weights_sha256','config_sha256'):
        if not hex64(getattr(expected, field)):
            raise ValueError('GAT_TRUSTED_HASH_REQUIRED')
    for field in ('source_generation','graph_generation','gat_generation'):
        text(getattr(expected, field))
    if set(expected_identity) != set(IDENTITY_KEYS):
        raise ValueError('GAT_SOURCE_IDENTITY_REQUIRED')
    src, artifact = Path(source).resolve(), Path(sidecar).resolve()
    if not discovery_roots or any(artifact.is_relative_to(Path(p).resolve()) for p in discovery_roots):
        raise ValueError('GAT_SIDECAR_IN_DISCOVERY_TREE')
    # MỚI (P27 review F1): missing files are contract rejections; samefile/os.stat would
    # otherwise raise an OSError carrying the absolute path.
    if not src.is_file():
        raise ValueError('GAT_SOURCE_MISSING')
    if not artifact.is_file():
        raise ValueError('GAT_SIDECAR_MISSING')
    if src == artifact or src.samefile(artifact):
        raise ValueError('GAT_BASE_SOURCE_MUST_BE_SEPARATE')
    if file_sha256(src) != expected.source_sha256 or file_sha256(artifact) != expected.sidecar_sha256:
        raise ValueError('GAT_FILE_GENERATION_MISMATCH')
    options = ValidationOptions(profile='canonical', chunk_rows=min(chunk_rows, 65536),
        buffer_bytes=buffer_bytes, temp_dir=Path(temp_dir))
    validated = validate_h5(src, options=options, expected_identity=dict(expected_identity),
        expected_ordered_digest=expected.ordered_rows_sha256, salt=salt)
    if not validated.usable:
        raise ValueError('GAT_CANONICAL_SOURCE_REQUIRED')
    n, d = validated.rows, validated.dim
    cache = min(buffer_bytes, 1024**2)
    max_rows = 0
    with h5py.File(src, 'r', rdcc_nbytes=cache) as base, h5py.File(artifact, 'r', rdcc_nbytes=cache) as gat:
        if text(base.attrs['generation']) != expected.source_generation:
            raise ValueError('GAT_SOURCE_GENERATION_MISMATCH')
        attrs = {
            'gat_source_sha256': expected.source_sha256,
            'gat_source_generation': expected.source_generation,
            'gat_source_ordered_rows_sha256': expected.ordered_rows_sha256,
            'gat_graph_source': expected.graph_source,
            'gat_graph_sha256': expected.graph_sha256,
            'gat_graph_generation': expected.graph_generation,
            'gat_weights_sha256': expected.weights_sha256,
            'gat_config_sha256': expected.config_sha256,
            'gat_generation': expected.gat_generation,
            'gat_scientific_profile': 'C', 'gat_dtype': 'float32',
            'gat_architecture': 'gatv2-2layer', 'gat_normalization': 'none',
            'gat_node_domain': 'single-slide',
        }
        for key, value in attrs.items():
            if text(gat.attrs.get(key)) != value:
                raise ValueError('GAT_LINEAGE_MISMATCH:' + key)
        for key in IDENTITY_KEYS:
            if text(gat.attrs.get('gat_source_' + key)) != expected_identity[key]:
                raise ValueError('GAT_SOURCE_IDENTITY_MISMATCH:' + key)
        for key, value in (('gat_version',1),('gat_num_layers',2),('gat_output_dim',d),('gat_committed_rows',n)):
            if integer(gat.attrs.get(key)) != value:
                raise ValueError('GAT_SHAPE_OR_VERSION_MISMATCH:' + key)
        for key in ('gat_heads','gat_hidden_dim'):
            if integer(gat.attrs.get(key)) < 1:
                raise ValueError('GAT_ARCHITECTURE_REQUIRED')
        integer(gat.attrs.get('gat_init_seed'))
        for key in ('gat_framework_version','gat_torch_version','gat_device',
                    'gat_activation','gat_edge_policy','gat_self_loop_policy',
                    'gat_residual_policy','gat_deterministic_policy'):
            text(gat.attrs.get(key))
        if text(gat.attrs.get('gat_framework')) != 'torch-geometric':
            raise ValueError('GAT_FRAMEWORK_REQUIRED')
        if text(gat.attrs.get('gat_weights_origin')) not in ('checkpoint','synthetic_fixture'):
            raise ValueError('GAT_WEIGHTS_ORIGIN_REQUIRED')
        if gat.attrs.get('gat_eval_mode') is None or not isinstance(gat.attrs['gat_eval_mode'], (bool, np.bool_)) or not gat.attrs['gat_eval_mode']:
            raise ValueError('GAT_EVAL_MODE_REQUIRED')
        if text(gat.attrs.get('gat_head_policy')) != 'average':
            raise ValueError('GAT_HEAD_POLICY_REQUIRED')
        granularity = text(gat.attrs.get('gat_node_granularity'))
        nodes = integer(gat.attrs.get('gat_num_nodes'))
        if granularity not in ('patch','tile') or not 1 <= nodes <= n:
            raise ValueError('GAT_NODE_DOMAIN_INVALID')
        if expected.graph_source == 'hnsw' and granularity != 'patch':
            raise ValueError('GAT_HNSW_PATCH_DOMAIN_REQUIRED')
        if granularity == 'patch' and nodes != n:
            raise ValueError('GAT_PATCH_NODE_COUNT_MISMATCH')
        shapes = {'gat_embedding': ((n,d),'float32'), 'patch_id': ((n,),'S100'),
            'source_row_sha256': ((n,),'S64'), 'source_patch_row': ((n,),'int64'), 'node_id': ((n,),'int64')}
        row_bytes = 0
        for key, (shape, dtype) in shapes.items():
            if key not in gat or not isinstance(gat.get(key, getlink=True), h5py.HardLink):
                raise ValueError('GAT_REQUIRED_LOCAL_DATASET:' + key)
            ds = gat[key]
            if not isinstance(ds, h5py.Dataset) or ds.is_virtual or ds.external or ds.shape != shape or ds.dtype != np.dtype(dtype):
                raise ValueError('GAT_DATASET_CONTRACT:' + key)
            if ds.chunks is None or np.prod(ds.chunks, dtype=object)*ds.dtype.itemsize > buffer_bytes:
                raise ValueError('GAT_CHUNK_DECODE_BUDGET:' + key)
            row_bytes += ds.dtype.itemsize * (d if key == 'gat_embedding' else 1)
        # Account for compared source IDs/digests, row indexes and finite masks.
        row_bytes += 100 + 64 + 8 + d
        rows = min(chunk_rows, 65536, buffer_bytes // row_bytes)
        if rows < 1:
            raise MemoryError('GAT_SINGLE_ROW_EXCEEDS_BUFFER')
        digest = hashlib.sha256()
        for start in range(0, n, rows):
            stop = min(n, start + rows)
            max_rows = max(max_rows, stop-start)
            values = gat['gat_embedding'][start:stop]
            if not np.isfinite(values).all():
                raise ValueError('GAT_NONFINITE_EMBEDDING')
            digest.update(memoryview(values).cast('B'))
            for left, right in (('patch_id','patch_id'),('source_row_sha256','row_sha256')):
                if not np.array_equal(gat[left][start:stop], base[right][start:stop]):
                    raise ValueError('GAT_ORDERED_ROW_MAPPING_MISMATCH')
            ids = np.arange(start, stop, dtype=np.int64)
            if not np.array_equal(gat['source_patch_row'][start:stop], ids):
                raise ValueError('GAT_SOURCE_PATCH_ROW_MISMATCH')
            node_ids = gat['node_id'][start:stop]
            if np.any(node_ids < 0) or np.any(node_ids >= nodes):
                raise ValueError('GAT_NODE_MAPPING_OUT_OF_DOMAIN')
            if granularity == 'patch' and not np.array_equal(node_ids, ids):
                raise ValueError('GAT_PATCH_NODE_MAPPING_MISMATCH')
        if text(gat.attrs.get('gat_embedding_sha256')) != digest.hexdigest():
            raise ValueError('GAT_EMBEDDING_DIGEST_MISMATCH')
    if file_sha256(src) != expected.source_sha256 or file_sha256(artifact) != expected.sidecar_sha256:
        raise ValueError('GAT_GENERATION_CHANGED_DURING_VALIDATION')
    return GatValidation(n, d, nodes, max_rows, row_bytes)
