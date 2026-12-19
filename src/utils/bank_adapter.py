"""# MỚI (P26): bounded legacy export and 07 CPU score shim.

No downstream activation is performed. Legacy readers still materialize NPZ;
the exporter alone does not certify their large-bank resource envelope.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import Iterable, Iterator
import zipfile

import h5py
import numpy as np

from src.kernel.streaming import iter_h5_chunks
from .artifact_transactions import atomic_output, atomic_write_json, file_sha256, _plain_path
from .cpp_backend import production_router
from .gpu import normalize_l2
from .h5_contract import ValidationOptions, validate_h5
from .hnsw_bank import (BankHandle, SearchBudget, reference_distances, novelty_distance, calibrate_scores,
                        bank_artifact_root,score_lineage_path)


def _npy_member(archive: zipfile.ZipFile,key: str,shape: tuple[int,...],dtype: np.dtype,
                blocks: Iterable[np.ndarray]) -> None:
    """Write standard NPY inside NPZ; values streamed in C row order."""
    count=0; expected=int(np.prod(shape))*dtype.itemsize
    with archive.open(key+'.npy','w',force_zip64=True) as f:
        np.lib.format.write_array_header_1_0(f,{'descr':np.lib.format.dtype_to_descr(dtype),
                                               'fortran_order':False,'shape':shape})
        for values in blocks:
            raw=np.ascontiguousarray(values,dtype=dtype).tobytes()
            f.write(raw); count+=len(raw)
    if count!=expected: raise ValueError('NPZ member has incomplete row bytes')


def export_legacy_bank(handle: BankHandle,path: str | Path,*,budget: SearchBudget=SearchBudget()) -> Path:
    """Export legacy bank key float32[B,D], without full bank loading."""
    if budget.bank_rows*(handle.dim*8+64)+16*1024**2>budget.payload_bytes:
        raise MemoryError('Legacy export chunk exceeds budget')
    def validate(p: Path) -> bool:
        with zipfile.ZipFile(p) as z:
            if z.namelist()!=['bank.npy'] or z.testzip() is not None: raise ValueError('Legacy bank NPZ rejected')
        return True
    with atomic_output(path,validate) as candidate,zipfile.ZipFile(candidate,'w',zipfile.ZIP_DEFLATED) as z:
        _npy_member(z,'bank',(handle.rows,handle.dim),np.dtype('float32'),(v for _,v,_ in handle.chunks(budget.bank_rows)))
    return Path(path).absolute()


def score_07(handle: BankHandle,source: str | Path,output: str | Path,*,topk: int=10,
             reference_size: int=10000,calibration: str='ecdf',budget: SearchBudget=SearchBudget(),
             engine: str='auto',artifact_root: str | Path | None=None) -> Path:
    """Preserve 07 schema/order/CPU L2+self-drop/ECDF. Scratch is disk-backed.

    ANN is deliberately absent from this legacy exact shim. Query chunks are
    written by absolute offsets; source digest is checked before publication.
    """
    source=Path(source).resolve(strict=True); output=_plain_path(output)
    artifacts=_plain_path(bank_artifact_root(output,artifact_root))
    # SỬA: declared source/flat-score discovery trees contain no private scratch.
    if output.is_relative_to(source.parent): raise ValueError('Score must be outside feature discovery tree')
    if artifacts.is_relative_to(source.parent) or artifacts.is_relative_to(output.parent):
        raise ValueError('Artifacts must be outside feature/score discovery trees')
    output.parent.mkdir(parents=True,exist_ok=True)
    artifacts.mkdir(parents=True,exist_ok=True)
    if calibration not in ('none','ecdf'): raise ValueError('This shim supports exact raw or ECDF routes')
    result=validate_h5(source,options=ValidationOptions(profile='canonical',chunk_rows=budget.query_rows,
        buffer_bytes=budget.payload_bytes//4,temp_dir=artifacts))
    with h5py.File(source,'r') as f:
        actual_identity=tuple((key,str(f.attrs.get(key,''))) for key,_ in handle.identity)
    if not result.usable or actual_identity!=handle.identity:
        raise ValueError('Query feature identity/contract mismatch')
    n=result.rows; source_hash=file_sha256(source)
    output.parent.mkdir(parents=True,exist_ok=True)
    # SỬA: calibration reference and queries use the same requested engine.
    # MỚI (P21-F2): one production router for reference + queries -> one effective backend.
    router=production_router()
    ref=reference_distances(handle,topk=topk,sample_size=reference_size,caller='07',
                           budget=budget,engine=engine,backend=router) if calibration=='ecdf' else None
    # Legacy Unicode width is determined by actual decoded IDs, without truncation.
    width=1
    with h5py.File(source,'r') as f:
        for start in range(0,n,budget.query_rows):
            width=max(width,max(len(bytes(v).decode('utf-8')) for v in f['patch_id'][start:start+budget.query_rows]))
    specs={'patch_id':np.dtype(f'U{width}'),'x':np.dtype('f4'),'y':np.dtype('f4'),
           'anomaly_score':np.dtype('f4'),'knn_distance':np.dtype('f4')}
    # Only this job's TemporaryDirectory is removed; no foreign generation cleanup.
    with tempfile.TemporaryDirectory(prefix='p26-score-',dir=artifacts) as scratch:
        scratch=Path(scratch)
        files={key:scratch/(key+'.bin') for key in specs}
        streams={key:p.open('wb') for key,p in files.items()}
        try:
            committed=0
            for chunk in iter_h5_chunks(source,chunk_rows=budget.query_rows):
                start,stop=chunk['start'],chunk['stop']
                if start!=committed: raise ValueError('Query row gap/overlap')
                q=normalize_l2(chunk['features'])
                sims=handle.search(q,topk,budget=budget,engine=engine,backend=router,
                                   renormalize_bank=handle.normalization_phase!='07_loaded').similarities
                # 07 raw route does not clip; only its self-reference is clipped.
                distance=(1.0-sims.mean(axis=1)).astype(np.float32)
                values={**chunk,'knn_distance':distance,
                        'anomaly_score':calibrate_scores(distance,ref) if ref is not None else distance}
                for key,dtype in specs.items(): streams[key].write(np.asarray(values[key],dtype=dtype).tobytes())
                committed=stop
            if committed!=n or file_sha256(source)!=source_hash: raise ValueError('Query generation changed/incomplete')
        finally:
            for f in streams.values(): f.close()
        def validate(p: Path) -> bool:
            with zipfile.ZipFile(p) as z:
                if z.testzip() is not None: raise ValueError('Score NPZ CRC mismatch')
            return True
        with atomic_output(output,validate) as candidate,zipfile.ZipFile(candidate,'w',zipfile.ZIP_DEFLATED) as z:
            for key,dtype in specs.items():
                def blocks(path: Path=files[key],dt: np.dtype=dtype) -> Iterator[np.ndarray]:
                    with path.open('rb') as f:
                        while True:
                            raw=f.read(budget.query_rows*dt.itemsize)
                            if not raw: break
                            yield np.frombuffer(raw,dtype=dt)
                _npy_member(z,key,(n,),dtype,blocks())
            label=f'knn_ecdf_topk{topk}' if ref is not None else f'knn_raw_topk{topk}'
            _npy_member(z,'score_source',(1,),np.dtype('S64'),[np.array([label.encode()],dtype='S64')])
    # Proof sidecar outside score discovery; required before a production consumer activates.
    # MỚI (P21-F2): additive provenance -- which kNN backend really produced the scores
    # (native and NumPy agree in formula, not in float32 summation order).
    knn_route=router.report()['knn']
    effective=knn_route.get('backend')
    proof=score_lineage_path(output,artifacts)
    atomic_write_json(proof,{'feature_sha256':source_hash,'ordered_rows_sha256':result.ordered_rows_sha256,
        'bank_generation':handle.generation,'bank_ordered_rows_sha256':handle.ordered_rows_sha256,
        'profile':'exact','precision':'cpu_float32','implementation':engine,'score_sha256':file_sha256(output),
        'rows':n,'identity':dict(handle.identity),'topk':topk,'calibration':calibration,
        'reference_size':reference_size if ref is not None else None,'reference_seed':42 if ref is not None else None,
        'reference_profile':'exact' if ref is not None else None,'reference_engine':engine if ref is not None else None,
        'implementation_effective':effective,
        'native_generation':knn_route.get('generation') if effective=='cpp' else None})
    return output
