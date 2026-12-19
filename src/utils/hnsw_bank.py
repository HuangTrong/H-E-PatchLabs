"""# MỚI (P26): immutable disk bank, exact streaming default, explicit ANN.

This is a FRONTEND adapter API, not a replacement for downstream 06/07/07c.
Only CPU float32 is certified here. No sampling, normalization or feature-H5
mutation occurs in build_bank/search. Caller adapters own those operations.
GenerationWriter owns publication/rebuild; abandoned generations are retained.
Payload admission is separate from process RSS/native allocator enforcement.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from typing import Any, Callable, Iterable, Iterator, Mapping

import numpy as np

from .artifact_transactions import (GenerationWriter, file_sha256, resolve_generation,
                                    ArtifactValidationError)
from .cpp_backend import BackendRouter, production_router
from .h5_contract import IDENTITY_KEYS
from .logger import get_logger

LOGGER = get_logger('hnsw_bank')
FIXED_BYTES = 16 * 1024**2  # SQLite cache, I/O, bounded metadata; not total RSS.


def _int(value: int, name: str, minimum: int = 1) -> int:
    if type(value) is not int or not minimum <= value < 2**63:
        raise ValueError(f'{name} must be a bounded integer >= {minimum}')
    return value


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _sha(value: str) -> str:
    if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Canonical SHA256 required')
    return value


def bank_artifact_root(output: str | Path,root: str | Path | None=None) -> Path:
    """# MỚI: sibling namespace outside the declared flat score directory."""
    target=Path(output).absolute()
    return Path(root).absolute() if root is not None else target.parent.parent/'.p26-artifacts'


def score_lineage_path(output: str | Path,root: str | Path | None=None) -> Path:
    """# MỚI: additive lineage locator; no sidecar in score discovery."""
    target=Path(output).absolute()
    return bank_artifact_root(target,root)/'lineage'/(_hash(str(target))+'.json')


def _identity(value: Mapping[str,str]) -> tuple[tuple[str,str],...]:
    if set(value)!=set(IDENTITY_KEYS) or any(not isinstance(v,str) or not v for v in value.values()):
        raise ValueError('Canonical bank identity required')
    _sha(value['checkpoint_sha256']); _sha(value['preprocess_sha256'])
    return tuple((k,value[k]) for k in IDENTITY_KEYS)


def _db(path: Path) -> sqlite3.Connection:
    db=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
    db.execute('PRAGMA cache_size=-2048')
    db.execute('PRAGMA temp_store=FILE')
    return db


@dataclass(frozen=True)
class SearchBudget:
    """Bound live array payloads; OS process budget must cover Python/native RSS."""
    payload_bytes: int = 128 * 1024**2
    query_rows: int = 128
    bank_rows: int = 4096

    def __post_init__(self) -> None:
        for key in ('payload_bytes','query_rows','bank_rows'):
            _int(getattr(self,key),key)


@dataclass(frozen=True)
class AnnConfig:
    """Explicit C profile: IVF Flat/IP with HNSW coarse; no PQ or silent fallback."""
    nlist: int = 16
    m: int = 16
    ef_construction: int = 80
    ef_search: int = 64
    nprobe: int = 8
    train_rows: int = 4096
    train_seed: int = 2602
    resident_bytes: int = 512 * 1024**2
    fallback: str = 'error'

    def __post_init__(self) -> None:
        for key in ('nlist','m','ef_construction','ef_search','nprobe','train_rows','resident_bytes'):
            _int(getattr(self,key),key)
        _int(self.train_seed,'train_seed',0)
        if self.nprobe>self.nlist or self.fallback not in ('error','exact'):
            raise ValueError('Invalid ANN search/fallback configuration')

    def estimate_bytes(self,rows: int,dim: int) -> int:
        # Conservative logical bound, native implementation still needs OS guard.
        return (FIXED_BYTES+rows*(4*dim+8)*4+self.nlist*(4*dim+8*self.m)*8+
                min(rows,self.train_rows)*(4*dim+16)*6)


@dataclass(frozen=True)
class BankBlock:
    """Selected rows in exact caller order. Digests/keys are local lineage only."""
    start: int
    vectors: np.ndarray
    owners: np.ndarray
    source_rows: np.ndarray
    source_generation: str
    patch_keys: np.ndarray
    row_sha256: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    similarities: np.ndarray
    row_ids: np.ndarray | None = None
    effective_profile: str = 'exact'
    reason: str | None = None
    start: int = 0


@dataclass(frozen=True)
class BankHandle:
    """Descriptor only; readers pin one validated generation, never reread CURRENT."""
    directory: Path
    generation: str
    rows: int
    dim: int
    identity: tuple[tuple[str,str],...]
    ordered_rows_sha256: str
    ann_config: AnnConfig | None = None
    faiss_version: str | None = None
    normalization_phase: str = 'bank'

    @classmethod
    def open(cls,root: str | Path,*,expected_identity: Mapping[str,str] | None = None,
             expected_generation: str | None = None) -> BankHandle:
        snapshot=resolve_generation(root)
        if expected_generation is not None and snapshot.generation!=expected_generation:
            raise ValueError('Bank generation changed')
        return cls._from_directory(snapshot.directory,snapshot.generation,expected_identity)

    @classmethod
    def _from_directory(cls,directory: Path,generation: str,
                        expected_identity: Mapping[str,str] | None = None) -> BankHandle:
        path=directory/'bank.json'
        if path.stat().st_size>65536: raise ValueError('Bank metadata exceeds bound')
        meta=json.loads(path.read_text(encoding='utf-8'))
        if meta['version']!=1 or meta['generation']!=generation or meta['dtype']!='float32':
            raise ValueError('Bank metadata mismatch')
        rows,dim=_int(meta['rows'],'rows'),_int(meta['dim'],'dim')
        ident=_identity(meta['identity'])
        if expected_identity is not None and ident!=_identity(expected_identity):
            raise ValueError('Bank embedding identity mismatch')
        for name in ('vectors.bin','mapping.sqlite'):
            if file_sha256(directory/name)!=meta['sha256'][name]: raise ValueError('Bank member mismatch')
        if (directory/'vectors.bin').stat().st_size!=rows*dim*4: raise ValueError('Bank vector shape mismatch')
        _validate_mapping(directory/'mapping.sqlite',rows,meta['ordered_rows_sha256'])
        config=AnnConfig(**meta['ann_config']) if meta['ann_config'] else None
        if config is not None:
            if file_sha256(directory/'ann.index')!=meta['sha256']['ann.index']:
                raise ValueError('ANN member mismatch')
        if (directory/'sources.sqlite').exists():
            if file_sha256(directory/'sources.sqlite')!=meta['sha256']['sources.sqlite']:
                raise ValueError('Bank source registry mismatch')
            _validate_sources(directory/'sources.sqlite',directory/'mapping.sqlite',rows)
        return cls(directory,generation,rows,dim,ident,meta['ordered_rows_sha256'],config,meta['faiss_version'],
                   meta.get('selection_config',{}).get('normalization_phase','bank'))

    def chunks(self,rows: int) -> Iterator[tuple[int,np.ndarray,np.ndarray]]:
        """Bound vector read plus numeric owners; no mmap or all-owner list."""
        _int(rows,'chunk rows')
        with (self.directory/'vectors.bin').open('rb') as f, closing(_db(self.directory/'mapping.sqlite')) as db:
            for start in range(0,self.rows,rows):
                count=min(rows,self.rows-start)
                raw=f.read(count*self.dim*4)
                if len(raw)!=count*self.dim*4: raise ValueError('Truncated pinned bank')
                vectors=np.frombuffer(raw,dtype='<f4').reshape(count,self.dim)
                owners=np.fromiter((r[0] for r in db.execute(
                    'SELECT owner FROM rows WHERE bank_row>=? AND bank_row<? ORDER BY bank_row',
                    (start,start+count))),dtype=np.int64,count=count)
                yield start,vectors,owners

    def read_rows(self,ids: np.ndarray,*,budget: SearchBudget = SearchBudget()) -> tuple[np.ndarray,np.ndarray]:
        """Read bounded row references; reference sampling RNG belongs to caller."""
        if ids.ndim!=1 or ids.dtype!=np.int64 or np.any(ids<0) or np.any(ids>=self.rows):
            raise ValueError('Invalid bank row IDs')
        if len(ids)*(self.dim*8+32)+FIXED_BYTES>budget.payload_bytes:
            raise MemoryError('Bank reference rows exceed budget')
        values=np.empty((len(ids),self.dim),dtype=np.float32)
        owners=np.empty(len(ids),dtype=np.int64)
        with (self.directory/'vectors.bin').open('rb') as f,closing(_db(self.directory/'mapping.sqlite')) as db:
            for out,row in enumerate(ids):
                f.seek(int(row)*self.dim*4)
                raw=f.read(self.dim*4)
                if len(raw)!=self.dim*4: raise ValueError('Truncated pinned bank')
                values[out]=np.frombuffer(raw,dtype='<f4')
                owners[out]=db.execute('SELECT owner FROM rows WHERE bank_row=?',(int(row),)).fetchone()[0]
        return values,owners

    def usable(self,owner: int | None) -> int:
        if owner is None: return self.rows
        _int(owner,'owner',0)
        with closing(_db(self.directory/'mapping.sqlite')) as db:
            excluded=db.execute('SELECT count(*) FROM rows WHERE owner=?',(owner,)).fetchone()[0]
        count=self.rows-excluded
        if count==0: raise ValueError('Every bank vector was excluded')
        return count

    def search(self,queries: np.ndarray,topk: int=10,*,exclude_owner: int | None=None,
               budget: SearchBudget=SearchBudget(),engine: str='auto',profile: str='exact',
               backend: BackendRouter | None=None,renormalize_bank: bool=False) -> SearchResult:
        """Sorted descending similarities; exact never auto-switches to ANN.

        Inputs must already have caller-specific L2/precision. This synchronous
        API has no job isolation; production callers use scripts/p26_bank.py.
        Exact neighbor IDs are omitted because the legacy tie order is undefined.
        """
        if (queries.ndim!=2 or queries.dtype!=np.float32 or queries.shape[1]!=self.dim or
                not np.isfinite(queries).all()): raise ValueError('Finite float32 queries with matching D required')
        if engine not in ('auto','python','cpp') or profile not in ('exact','ann_hnsw'):
            raise ValueError('Invalid implementation or science profile')
        _int(topk,'topk',0)
        k=max(1,min(topk,self.usable(exclude_owner)))
        if queries.nbytes+len(queries)*k*12+FIXED_BYTES>budget.payload_bytes:
            raise MemoryError('Query/output arrays exceed budget; stream query ranges')
        if profile=='ann_hnsw':
            if renormalize_bank: raise ValueError('ANN index normalization must match stored vectors')
            return self._ann_search(queries,k,exclude_owner,budget,engine,backend)
        # SỬA (P21-F2): approved production route; engine='python' never discovers native.
        router=backend or production_router()
        native=router.resolve('knn','cosine_topk',engine)
        qrows,brows=budget.query_rows,budget.bank_rows
        def bound() -> int:
            return (queries.nbytes+len(queries)*k*4+FIXED_BYTES+
                    qrows*(self.dim*8+k*40)+brows*(self.dim*8+64)+qrows*brows*16)
        while bound()>budget.payload_bytes:
            if qrows>=brows and qrows>1: qrows=max(1,qrows//2)
            elif brows>1: brows=max(1,brows//2)
            elif qrows>1: qrows=max(1,qrows//2)
            else: raise MemoryError('Minimum exact chunk exceeds hard payload cap')
        output=np.empty((len(queries),k),dtype=np.float32)
        for start in range(0,len(queries),qrows):
            q=np.ascontiguousarray(queries[start:start+qrows])
            best=None
            for _,vectors,owners in self.chunks(brows):
                if renormalize_bank:
                    from .gpu import normalize_l2
                    vectors=normalize_l2(vectors)
                mask=None if exclude_owner is None else owners==exclude_owner
                usable=len(vectors) if mask is None else int((~mask).sum())
                if not usable: continue
                local_k=min(k,usable)
                if native is None:
                    sims=q@vectors.T
                    if mask is not None: sims[:,mask]=-np.inf
                    part=np.partition(sims,-local_k,axis=1)[:,-local_k:].copy()
                    del sims
                else:
                    # C++ accepts uint8, not bool; inherited P21 FP32/GIL rules.
                    part=native(q,vectors,local_k,exclude_mask=None if mask is None else mask.astype(np.uint8),
                                use_half=False,query_chunk=len(q),bank_chunk=len(vectors),budget_bytes=budget.payload_bytes)
                candidates=part if best is None else np.concatenate((best,part),axis=1)
                keep=min(k,candidates.shape[1])
                best=np.partition(candidates,-keep,axis=1)[:,-keep:].copy()
                del candidates,part
            if best is None or best.shape[1]!=k or not np.isfinite(best).all():
                raise ValueError('Incomplete exact search; no sentinel neighbors accepted')
            output[start:start+len(q)]=-np.sort(-best,axis=1)
        return SearchResult(output)

    def _ann_search(self,q: np.ndarray,k: int,owner: int | None,budget: SearchBudget,
                    engine: str,backend: BackendRouter | None) -> SearchResult:
        config=self.ann_config
        if config is None: raise ValueError('This generation has no explicit ANN profile')
        if engine=='python': raise ValueError('ANN requires FAISS native implementation; use exact for Python')
        if config.estimate_bytes(self.rows,self.dim)+q.nbytes*4+len(q)*k*24>config.resident_bytes:
            raise MemoryError('Resident ANN search exceeds cap; on-disk ANN is not certified')
        try: import faiss
        except ImportError:
            if config.fallback!='exact': raise RuntimeError('FAISS unavailable; no silent ANN fallback') from None
            result=self.search(q,k,exclude_owner=owner,budget=budget,engine='python')
            return SearchResult(result.similarities,effective_profile='exact',reason='FAISS unavailable; calibration invalidation required')
        if faiss.__version__!=self.faiss_version: raise ValueError('FAISS version differs from bank generation')
        index=faiss.read_index(str(self.directory/'ann.index'))
        _verify_ann(index,config,self.rows,self.dim,faiss)
        quantizer=faiss.downcast_index(index.quantizer)
        quantizer.hnsw.efSearch=config.ef_search
        params=faiss.SearchParametersIVF()
        params.nprobe=config.nprobe
        coarse=faiss.SearchParametersHNSW()
        coarse.efSearch=config.ef_search
        params.quantizer_params=coarse
        selector_range=selector=None  # Own all native buffers for the entire search.
        if owner is not None:
            with closing(_db(self.directory/'mapping.sqlite')) as db:
                lo,hi,count=db.execute('SELECT min(bank_row),max(bank_row),count(*) FROM rows WHERE owner=?',(owner,)).fetchone()
            if count:
                if hi-lo+1!=count: raise ValueError('ANN LOO requires contiguous owner ranges')
                selector_range=faiss.IDSelectorRange(int(lo),int(hi)+1)
                selector=faiss.IDSelectorNot(selector_range)
                params.sel=selector
        values=np.empty((len(q),k),dtype=np.float32)
        ids=np.empty((len(q),k),dtype=np.int64)
        fallback_used=False
        for start in range(0,len(q),budget.query_rows):
            stop=min(start+budget.query_rows,len(q))
            scores,rows=index.search(np.ascontiguousarray(q[start:stop]),k,params=params)
            valid=np.all(rows>=0) and np.all(rows<self.rows) and np.isfinite(scores).all()
            if valid:
                valid=all(len(np.unique(row))==k for row in rows)
                if owner is not None:
                    _,selected_owners=self.read_rows(rows.ravel().astype(np.int64),budget=budget)
                    valid=valid and not np.any(selected_owners==owner)
            if not valid:
                if config.fallback!='exact': raise ValueError('ANN returned missing/invalid neighbors')
                scores=self.search(q[start:stop],k,exclude_owner=owner,budget=budget,engine='python').similarities
                fallback_used=True
            values[start:stop]=scores
            ids[start:stop]=rows
        # A mixed exact/ANN result has no valid calibration provenance. Fail closed.
        if fallback_used:
            exact=self.search(q,k,exclude_owner=owner,budget=budget,engine='python')
            return SearchResult(exact.similarities,effective_profile='exact',reason='ANN underfilled; full exact fallback; invalidate calibration')
        return SearchResult(values,ids,'ann_hnsw')


def _validate_mapping(path: Path,rows: int,ordered: str) -> dict[str,Any]:
    h=hashlib.sha256()
    with closing(_db(path)) as db:
        if db.execute('PRAGMA quick_check').fetchone()!=('ok',): raise ValueError('Corrupt row mapping')
        count=0
        for row,digest in db.execute('SELECT bank_row,row_sha256 FROM rows ORDER BY bank_row'):
            if row!=count: raise ValueError('Bank mapping row offset mismatch')
            h.update(bytes.fromhex(_sha(digest))); count+=1
        if count!=rows or h.hexdigest()!=ordered: raise ValueError('Selected row digest/count mismatch')
    return {'rows':rows,'ordered_rows_sha256':ordered}


def _verify_ann(index: Any,config: AnnConfig,rows: int,dim: int,faiss: Any) -> None:
    if (not isinstance(index,faiss.IndexIVFFlat) or not index.is_trained or index.ntotal!=rows or
            index.d!=dim or index.nlist!=config.nlist or index.metric_type!=faiss.METRIC_INNER_PRODUCT):
        raise ValueError('ANN index metric/shape/training mismatch')
    coarse=faiss.downcast_index(index.quantizer)
    if (not isinstance(coarse,faiss.IndexHNSWFlat) or coarse.metric_type!=faiss.METRIC_INNER_PRODUCT or
            coarse.hnsw.nb_neighbors(1)!=config.m or coarse.hnsw.efConstruction!=config.ef_construction or
            coarse.hnsw.efSearch!=config.ef_search or index.nprobe!=config.nprobe):
        raise ValueError('ANN quantizer/search configuration mismatch')


def build_bank(root: str | Path,blocks: Callable[[],Iterable[BankBlock]],*,rows: int,dim: int,
               identity: Mapping[str,str],source_sha256: str,ordered_rows_sha256: str,
               selection_config: Mapping[str,Any] | None=None,ann: AnnConfig | None=None,
               budget: SearchBudget=SearchBudget(),disk_bytes: int=4*1024**3,
               expected_generation: str | None=None,_checkpoint: Callable[[str],None] | None=None,
               source_registry: str | Path | None=None) -> BankHandle:
    """Publish vectors/mapping/index/metadata together; no membership changes.

    A failure retains the old pointer. Retry rebuilds an unpublished generation.
    No partial sampling/index replay is claimed; no foreign staging is deleted.
    """
    rows,dim=_int(rows,'rows'),_int(dim,'dim')
    ident=_identity(identity)
    _sha(source_sha256); _sha(ordered_rows_sha256); _int(disk_bytes,'disk_bytes')
    root=Path(root).absolute()
    root.mkdir(parents=True,exist_ok=True)
    required_disk=rows*(dim*4+512)+32*1024**2
    if ann is not None:
        if ann.estimate_bytes(rows,dim)>ann.resident_bytes:
            raise MemoryError('ANN resident build exceeds cap; use exact or a certified disk ANN route')
        if min(rows,ann.train_rows)<39*ann.nlist:
            raise ValueError('Training set too small for configured IVF clusters')
        required_disk+=rows*(dim*4+16)*2
    if required_disk>disk_bytes or required_disk>shutil.disk_usage(root).free:
        raise MemoryError('Bank generation exceeds available/configured temp disk')
    provenance={'source_fingerprint':source_sha256,'config_sha256':_hash({'selection':selection_config or {},'ann':asdict(ann) if ann else None}),
                'model_version':_hash(dict(ident)),'ordered_rows_sha256':ordered_rows_sha256,
                'row_count':rows,'row_range':[0,rows],'geometry_version':'P26-selected-feature-rows-v1'}
    required=['vectors.bin','mapping.sqlite','bank.json']+(['ann.index'] if ann else [])+(['sources.sqlite'] if source_registry else [])
    with GenerationWriter(root,provenance,required_files=required,expected_generation=expected_generation,_checkpoint=_checkpoint) as writer:
        mapping=writer.directory/'mapping.work'
        def produce(path: Path) -> None:
            with closing(sqlite3.connect(mapping)) as db,path.open('xb') as f:
                db.execute('PRAGMA cache_size=-2048'); db.execute('PRAGMA temp_store=FILE')
                db.execute(f'PRAGMA max_page_count={disk_bytes//4096}')
                db.execute('CREATE TABLE rows(bank_row INTEGER PRIMARY KEY,owner INTEGER NOT NULL,source_row INTEGER NOT NULL,source_generation TEXT NOT NULL,patch_key TEXT NOT NULL,row_sha256 TEXT NOT NULL)')
                db.execute('CREATE INDEX owner_rows ON rows(owner,bank_row)')
                offset=0
                for block in blocks():
                    v=block.vectors; n=len(v)
                    if (block.start!=offset or v.ndim!=2 or v.shape[1]!=dim or v.dtype!=np.float32 or
                            n==0 or offset+n>rows or not np.isfinite(v).all()):
                        raise ValueError('Bank block shape/order/finite mismatch')
                    if n*(dim*12+2048)+FIXED_BYTES>budget.payload_bytes or n>budget.bank_rows:
                        raise MemoryError('Bank producer block exceeds payload/row cap')
                    if not isinstance(block.source_generation,str) or not 0<len(block.source_generation)<=256:
                        raise ValueError('Source generation required')
                    if (block.owners.shape!=(n,) or block.owners.dtype!=np.int64 or np.any(block.owners<0) or
                            block.source_rows.shape!=(n,) or block.source_rows.dtype!=np.int64 or np.any(block.source_rows<0) or
                            block.patch_keys.shape!=(n,) or block.row_sha256.shape!=(n,)):
                        raise ValueError('Bank lineage row shape/dtype mismatch')
                    f.write(np.ascontiguousarray(v,dtype='<f4').tobytes())
                    db.executemany('INSERT INTO rows VALUES (?,?,?,?,?,?)',(
                        (offset+i,int(block.owners[i]),int(block.source_rows[i]),block.source_generation,
                         _sha(bytes(block.patch_keys[i]).decode('ascii')),_sha(bytes(block.row_sha256[i]).decode('ascii')))
                        for i in range(n)))
                    db.commit(); offset+=n
                    if _checkpoint: _checkpoint('bank_range')
                if offset!=rows: raise ValueError('Bank has uncommitted/missing rows')
        writer.add('vectors.bin',produce,kind='binary',validator=lambda p: p.stat().st_size==rows*dim*4)
        writer.add('mapping.sqlite',lambda p: shutil.copyfile(mapping,p),kind='binary',
                   validator=lambda p: _validate_mapping(p,rows,ordered_rows_sha256))
        mapping.unlink()  # Only this writer's private work file.
        if source_registry:
            writer.add('sources.sqlite',lambda p: shutil.copyfile(source_registry,p),kind='binary',
                       validator=lambda p: _validate_sources(p,writer.directory/'mapping.sqlite',rows))
        ann_version=None
        training_info=None
        if ann:
            import faiss
            ann_version=faiss.__version__
            def produce_ann(path: Path) -> None:
                nonlocal training_info
                # Separate bounded Algorithm-R training sample; bank sampling RNG untouched.
                size=min(rows,ann.train_rows)
                rng=np.random.default_rng(ann.train_seed)
                training=np.empty((size,dim),dtype=np.float32)
                digest=hashlib.sha256(); seen=0
                with (writer.directory/'vectors.bin').open('rb') as f:
                    while seen<rows:
                        raw=f.read(min(budget.bank_rows,rows-seen)*dim*4)
                        values=np.frombuffer(raw,dtype='<f4').reshape(-1,dim)
                        for vector in values:
                            if seen<size: training[seen]=vector
                            else:
                                slot=int(rng.integers(0,seen+1))
                                if slot<size: training[slot]=vector
                            seen+=1
                if len(np.unique(training,axis=0))<ann.nlist: raise ValueError('Too few unique training vectors')
                training_info={'rows':size,'seed':ann.train_seed,'sample_policy':'Algorithm-R over ordered selected bank',
                               'vectors_sha256':hashlib.sha256(training.tobytes()).hexdigest(),
                               'source_ordered_rows_sha256':ordered_rows_sha256}
                quantizer=faiss.IndexHNSWFlat(dim,ann.m,faiss.METRIC_INNER_PRODUCT)
                quantizer.hnsw.efConstruction=ann.ef_construction
                quantizer.hnsw.efSearch=ann.ef_search
                index=faiss.IndexIVFFlat(quantizer,dim,ann.nlist,faiss.METRIC_INNER_PRODUCT)
                index.cp.seed=ann.train_seed
                index.train(training)
                del training
                index.nprobe=ann.nprobe
                with (writer.directory/'vectors.bin').open('rb') as f:
                    start=0
                    while start<rows:
                        count=min(budget.bank_rows,rows-start)
                        raw=f.read(count*dim*4)
                        index.add_with_ids(np.frombuffer(raw,dtype='<f4').reshape(count,dim),np.arange(start,start+count,dtype=np.int64))
                        start+=count
                        if _checkpoint: _checkpoint('ann_add')
                _verify_ann(index,ann,rows,dim,faiss)
                faiss.write_index(index,str(path))
            writer.add('ann.index',produce_ann,kind='binary',validator=lambda p: p.stat().st_size>0)
        meta={'version':1,'generation':writer.generation,'rows':rows,'dim':dim,'dtype':'float32',
              'identity':dict(ident),'ordered_rows_sha256':ordered_rows_sha256,'metric':'inner_product',
              'exact_default':True,'selection_config':dict(selection_config or {}),
              'ann_config':asdict(ann) if ann else None,'faiss_version':ann_version,
              'ann_training':training_info,
              'sha256':{name:file_sha256(writer.directory/name) for name in required if name!='bank.json'}}
        writer.add_json('bank.json',meta)
        BankHandle._from_directory(writer.directory,writer.generation)
        snapshot=writer.commit()
        return BankHandle._from_directory(snapshot.directory,snapshot.generation)


def _validate_sources(path: Path,mapping: Path,rows: int) -> dict[str,Any]:
    """Pin the source-generation mapping in the same bank transaction."""
    with closing(_db(path)) as db,closing(_db(mapping)) as rowdb:
        if db.execute('PRAGMA quick_check').fetchone()!=('ok',): raise ValueError('Source registry corrupt')
        if db.execute('SELECT count(*) FROM selected').fetchone()[0]!=rows: raise ValueError('Source registry count mismatch')
        for bank_row,owner,row,generation in rowdb.execute('SELECT bank_row,owner,source_row,source_generation FROM rows ORDER BY bank_row'):
            if db.execute('SELECT owner,source_row FROM selected WHERE bank_row=?',(bank_row,)).fetchone()!=(owner,row):
                raise ValueError('Source registry row mismatch')
            source=db.execute('SELECT generation,n_rows FROM sources WHERE owner=?',(owner,)).fetchone()
            if source is None or source[0]!=generation or row>=source[1]: raise ValueError('Source registry generation mismatch')
    return {'rows':rows}


def novelty_distance(similarities: np.ndarray,agg: str='mean',trim_m: int=1) -> np.ndarray:
    """Preserve 07c sorted top-k aggregate and clip(1-aggregate,0,2)."""
    if agg=='mean': value=similarities.mean(axis=1)
    elif agg=='kth': value=similarities[:,-1]
    elif agg=='trimmed':
        k=similarities.shape[1]; m=max(0,min(int(trim_m),(k-1)//2))
        value=similarities[:,m:k-m].mean(axis=1)
    else: raise ValueError('Unsupported aggregate')
    return np.clip(1.0-value,0.0,2.0).astype(np.float32)


def reference_distances(handle: BankHandle,*,topk: int=10,sample_size: int=10000,seed: int=42,
                        caller: str='07',agg: str='mean',trim_m: int=1,leave_one_slide_out: bool=True,
                        budget: SearchBudget=SearchBudget(),profile: str='exact',engine: str='auto',
                        backend: BackendRouter | None=None) -> np.ndarray:
    """Preserve caller RNG/self-drop versus slide LOO; explicit backend profile.

    NumPy choice can allocate O(B). Reject when this reference sampler cannot
    be admitted; no different sampling algorithm/sequence is silently used.
    """
    from .gpu import normalize_l2
    _int(sample_size,'sample_size'); _int(seed,'seed',0)
    size=min(sample_size,handle.rows)
    if handle.rows*16+size*(handle.dim*12+128)+FIXED_BYTES>budget.payload_bytes:
        raise MemoryError('Legacy reference RNG workspace not admitted')
    ids=np.sort(np.random.default_rng(seed).choice(handle.rows,size=size,replace=False)).astype(np.int64)
    vectors,owners=handle.read_rows(ids,budget=budget)
    if caller=='07':
        # 07 normalizes the loaded bank again; caller must build a search view
        # with that same normalization when exact byte parity is required.
        repeat=handle.normalization_phase!='07_loaded'
        searched=handle.search(normalize_l2(vectors) if repeat else vectors,topk+1,budget=budget,renormalize_bank=repeat,
                               profile=profile,engine=engine,backend=backend)
        if searched.effective_profile!=profile: raise ValueError('Reference profile fallback requires explicit calibration invalidation')
        sims=searched.similarities
        trimmed=sims[:,1:] if sims.shape[1]>1 else sims
        return np.sort(novelty_distance(trimmed))
    if caller!='07c': raise ValueError('Caller must be 07 or 07c')
    output=np.empty(size,dtype=np.float32)
    if leave_one_slide_out:
        for owner in np.unique(owners):
            which=np.flatnonzero(owners==owner)
            searched=handle.search(normalize_l2(vectors[which].astype(np.float32)),topk,exclude_owner=int(owner),budget=budget,
                                   profile=profile,engine=engine,backend=backend)
            if searched.effective_profile!=profile: raise ValueError('Reference profile fallback requires explicit calibration invalidation')
            sims=searched.similarities
            output[which]=novelty_distance(sims,agg,trim_m)
    else:
        searched=handle.search(normalize_l2(vectors.astype(np.float32)),topk,budget=budget,profile=profile,engine=engine,backend=backend)
        if searched.effective_profile!=profile: raise ValueError('Reference profile fallback requires explicit calibration invalidation')
        output=novelty_distance(searched.similarities,agg,trim_m)
    return np.sort(output)


def calibrate_scores(distances: np.ndarray,reference_sorted: np.ndarray) -> np.ndarray:
    """Caller ECDF uses searchsorted side=right, unchanged."""
    if reference_sorted.size==0: raise ValueError('Reference distribution is empty')
    return np.clip(np.searchsorted(reference_sorted,distances,side='right')/float(reference_sorted.size),0,1).astype(np.float32)
