"""# MỚI (P26): disk selection adapter for snapshot 06 and 07c CPU callers.

Legacy reservoir defect is deliberately reproduced for parity, not corrected:
once full, total_seen == take and every incoming row replaces a random slot.
Only P22/P23 may migrate that scientific membership with an explicit FIX.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
from typing import Iterator

import h5py
import numpy as np

from .artifact_transactions import atomic_output, file_sha256
from .feature_source import FeatureSource
from .gpu import normalize_l2
from .h5_contract import ValidationOptions, validate_h5, IDENTITY_KEYS
from .hnsw_bank import BankBlock, BankHandle, SearchBudget, AnnConfig, build_bank, _hash, _db
from .privacy import pseudonymize


def build_selected_bank(source: FeatureSource,root: str | Path,*,caller: str='06',bank_size: int=50000,
                        seed: int=42,max_per_slide: int | None=None,budget: SearchBudget=SearchBudget(),
                        selection_path: str | Path,ann: AnnConfig | None=None,
                        normalization_phase: str='bank',expected_generation: str | None=None,
                        disk_bytes: int=4*1024**3) -> BankHandle:
    """Selected vector membership/order/RNG match the unmodified CPU snapshot.

    All sources must pass canonical P02 validation. Selection registry remains
    local outside discovery. No UNKNOWN encoder identity or coordinate repair.
    This is one cohort job; caller provides an isolated OS process.
    """
    if caller not in ('06','07c') or type(bank_size) is not int or bank_size<1 or (caller=='07c' and bank_size<2):
        raise ValueError('Invalid caller/bank size')
    if type(seed) is not int or seed<0 or (max_per_slide is not None and (type(max_per_slide) is not int or max_per_slide<1)):
        raise ValueError('Invalid sampling seed/quota')
    if normalization_phase not in ('bank','07_loaded'): raise ValueError('Unknown normalization phase')
    selection=Path(selection_path).absolute()
    with closing(_db(source.catalog)) as catalog_db:
        feature_root=Path(catalog_db.execute("SELECT value FROM meta WHERE key='root'").fetchone()[0]).resolve()
    if Path(root).resolve().is_relative_to(feature_root) or selection.resolve().is_relative_to(feature_root):
        raise ValueError('Bank/selection must be outside feature discovery tree')
    if selection.resolve().is_relative_to(source.catalog.parent.resolve()) and selection==source.catalog:
        raise ValueError('Selection may not replace the source catalog')
    rng=np.random.default_rng(seed)
    identity=None; dim=0; count=0; total=0
    source_digest=hashlib.sha256(); ordered=hashlib.sha256()
    members=len(source)
    if members==0: raise ValueError('No source members')
    quota=max(1,bank_size//members)
    if max_per_slide: quota=min(quota,max_per_slide)
    with atomic_output(selection,lambda p: True) as candidate,closing(sqlite3.connect(candidate)) as db:
        db.execute('PRAGMA cache_size=-2048'); db.execute('PRAGMA temp_store=FILE')
        db.execute(f'PRAGMA max_page_count={disk_bytes//4096}')
        db.executescript('CREATE TABLE sources(owner INTEGER PRIMARY KEY,path TEXT,slide_key TEXT UNIQUE,sha256 TEXT,generation TEXT,n_rows INTEGER);'
                         'CREATE TABLE selected(bank_row INTEGER PRIMARY KEY,owner INTEGER,source_row INTEGER);'
                         'CREATE TABLE pool(slot INTEGER PRIMARY KEY,source_row INTEGER);')
        remaining=bank_size
        for owner,record in enumerate(source.records()):
            result=validate_h5(record.path,options=ValidationOptions(profile='canonical',chunk_rows=budget.bank_rows,
                buffer_bytes=budget.payload_bytes//4,temp_dir=selection.parent,sqlite_max_bytes=disk_bytes))
            if not result.ok or result.identity is None: raise ValueError('Canonical feature provenance rejected')
            with h5py.File(record.path,'r') as f:
                generation=str(f.attrs['generation'])
                # Validator's public identity is pseudonymized; read canonical
                # values locally after validation, never use report hashes as attrs.
                actual_identity={key:str(f.attrs[key]) for key in IDENTITY_KEYS}
            if identity is None: identity=actual_identity; dim=result.dim
            if identity!=actual_identity or dim!=result.dim: raise ValueError('Mixed embedding identities/dimensions')
            db.execute('INSERT INTO sources VALUES (?,?,?,?,?,?)',(owner,str(record.path),pseudonymize(record.slide_id),record.sha256,generation,result.rows))
            source_digest.update(bytes.fromhex(record.sha256))
            n=result.rows; total+=n
            take=min(n,quota) if caller=='07c' else min(n,remaining,
                min(max_per_slide,max(1,remaining//(members-owner))) if max_per_slide else max(1,remaining//(members-owner)))
            db.execute('DELETE FROM pool')
            if take<n and take>0:
                db.executemany('INSERT INTO pool VALUES (?,?)',((i,i) for i in range(take)))
                for row in range(take,n):
                    # Preserve old RNG calls and old defect exactly; no Algorithm-R claim.
                    if rng.random()<take/take:
                        slot=int(rng.integers(0,take))
                        db.execute('UPDATE pool SET source_row=? WHERE slot=?',(row,slot))
            else:
                db.executemany('INSERT INTO pool VALUES (?,?)',((i,i) for i in range(take)))
            with h5py.File(record.path,'r',rdcc_nbytes=1024**2) as f:
                for slot,row in db.execute('SELECT slot,source_row FROM pool ORDER BY slot'):
                    db.execute('INSERT INTO selected VALUES (?,?,?)',(count,owner,row))
                    ordered.update(bytes.fromhex(bytes(f['row_sha256'][row]).decode('ascii')))
                    count+=1
            remaining-=take; db.commit()
            if file_sha256(record.path)!=record.sha256: raise ValueError('Source changed during selection')
        db.execute('DROP TABLE pool'); db.commit()
    if not count: raise ValueError('No bank vectors collected')
    def blocks() -> Iterator[BankBlock]:
        with closing(_db(selection)) as db:
            for owner,path,_,sha,generation,_ in db.execute('SELECT * FROM sources ORDER BY owner'):
                if file_sha256(path)!=sha: raise ValueError('Source changed after selection')
                with h5py.File(path,'r',rdcc_nbytes=1024**2) as f:
                    cursor=db.execute('SELECT bank_row,source_row FROM selected WHERE owner=? ORDER BY bank_row',(owner,))
                    while True:
                        entries=cursor.fetchmany(min(budget.bank_rows,max(1,(budget.payload_bytes-16*1024**2)//(dim*16+2048))))
                        if not entries: break
                        n=len(entries); values=np.empty((n,dim),dtype=np.float32)
                        patch=np.empty(n,dtype='S64'); digests=np.empty(n,dtype='S64')
                        for i,(_,row) in enumerate(entries):
                            values[i]=f['features'][row:row+1][0]
                            patch[i]=hashlib.sha256(bytes(f['patch_id'][row])).hexdigest().encode()
                            digests[i]=f['row_sha256'][row]
                        values=normalize_l2(values)
                        if normalization_phase=='07_loaded': values=normalize_l2(values)
                        yield BankBlock(entries[0][0],values,np.full(n,owner,dtype=np.int64),
                                        np.array([r[1] for r in entries],dtype=np.int64),generation,patch,digests)
                if file_sha256(path)!=sha: raise ValueError('Source changed during bank construction')
    return build_bank(root,blocks,rows=count,dim=dim,identity=identity,source_sha256=source_digest.hexdigest(),
        ordered_rows_sha256=ordered.hexdigest(),selection_config={'caller':caller,'bank_size':bank_size,'seed':seed,
        'max_per_slide':max_per_slide,'total_vectors_seen':total,'source_catalog_sha256':file_sha256(source.catalog),
        'normalization_phase':normalization_phase,'reservoir_semantics':'snapshot defect preserved'},ann=ann,
        budget=budget,expected_generation=expected_generation,disk_bytes=disk_bytes,source_registry=selection)
