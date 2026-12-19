"""# MỚI: FRONTEND P26 jobs; one contained OS process per bank/slide job."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True

from src.kernel.process_supervisor import supervise
from src.kernel import task_ledger
from src.utils.artifact_transactions import atomic_write_json,file_sha256,_plain_path
from src.utils.config import load_config
from src.utils.hnsw_bank import BankHandle,SearchBudget,AnnConfig,_hash,bank_artifact_root,score_lineage_path
from src.utils.logger import get_logger

LOGGER=get_logger('p26_bank')


def worker(request: Path) -> None:
    """Only descriptors cross the process boundary; no vector IPC queue."""
    value=json.loads(request.read_text(encoding='utf-8'))
    budget=SearchBudget(**value['budget'])
    if value['operation']=='build':
        from src.utils.feature_source import FeatureSource
        from src.utils.bank_sampling import build_selected_bank
        root=Path(value['features']).resolve(strict=True)
        out=Path(value['output']).resolve()
        scratch=Path(value['scratch']).resolve()
        if out.is_relative_to(root) or scratch.is_relative_to(root):
            raise ValueError('Bank/scratch must be outside feature discovery tree')
        source=FeatureSource.build(root,scratch/'catalog.sqlite',mode='tree')
        ann=AnnConfig(**value['ann']) if value['profile']=='ann_hnsw' else None
        if ann is not None and value['engine']=='python': raise ValueError('ANN is a native FAISS implementation')
        handle=build_selected_bank(source,out,selection_path=scratch/'selection.sqlite',caller=value['caller'],
                 bank_size=value['bank_size'],seed=value['seed'],budget=budget,ann=ann)
        print(json.dumps({'status':'PASS','generation':handle.generation,'rows':handle.rows,'dim':handle.dim}))
    elif value['operation']=='score':
        from src.utils.bank_adapter import score_07
        if value['profile']!='exact': raise ValueError('Legacy 07 score namespace is exact only')
        handle=BankHandle.open(value['bank'])
        score_07(handle,value['features'],value['output'],topk=value['topk'],reference_size=value['reference_size'],
                 budget=budget,engine=value['engine'],artifact_root=value['artifact_root'])
        print(json.dumps({'status':'PASS','bank_generation':handle.generation}))
    else: raise ValueError('Unknown operation')


def main() -> int:
    parser=argparse.ArgumentParser(description='P26 frontend bank/score adapter (CPU float32)')
    parser.add_argument('operation',choices=['build','score'])
    parser.add_argument('--features',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--bank')
    parser.add_argument('--caller',choices=['06','07c'],default='06')
    parser.add_argument('--bank-size',type=int,default=50000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--topk',type=int,default=10)
    parser.add_argument('--reference-size',type=int,default=10000)
    parser.add_argument('--engine',choices=['auto','python','cpp'],default='auto')
    parser.add_argument('--profile',choices=['exact','ann_hnsw'],default='exact')
    parser.add_argument('--config')
    parser.add_argument('--artifact-root')
    parser.add_argument('--rss-mb',type=int,default=2048)
    parser.add_argument('--timeout',type=float,default=300)
    parser.add_argument('--retries',type=int,choices=[0,1],default=0)
    args=parser.parse_args()
    if args.operation=='score' and not args.bank: parser.error('--bank is required for scoring')
    config=load_config(args.config).get('p26',{}) if args.config else {}
    # SỬA: reject traversal/links before scratch or ledger writes.
    output=_plain_path(args.output)
    if not output.is_relative_to(ROOT.resolve()): raise ValueError('P26 outputs must stay in FRONTEND')
    if not math.isfinite(args.timeout) or args.timeout<=0 or args.rss_mb<1:
        raise ValueError('Finite positive process budgets required')
    # SỬA: jobs/proof live outside declared source and score discovery trees.
    artifacts=_plain_path(bank_artifact_root(output,args.artifact_root))
    feature_root=Path(args.features).resolve()
    if args.operation=='score': feature_root=feature_root.parent
    if not artifacts.is_relative_to(ROOT.resolve()): raise ValueError('P26 artifacts must stay in FRONTEND')
    if (output.is_relative_to(feature_root) or artifacts.is_relative_to(feature_root) or
            artifacts.is_relative_to(output.parent)):
        raise ValueError('Artifacts/output must be outside discovery trees')
    scratch=artifacts/('p26-job-'+uuid.uuid4().hex)
    scratch.mkdir(parents=True)
    value=vars(args).copy()
    value.update(output=str(output),features=str(Path(args.features).resolve()),scratch=str(scratch),artifact_root=str(artifacts),
                 budget=config.get('budget',{}),ann=config.get('ann',{}))
    request=scratch/'request.json'
    atomic_write_json(request,value)
    key=task_ledger.make_task_key(str(Path(args.features).resolve()),args.operation,
                                  {'request_sha256':file_sha256(request)})
    ledger=output.parent/'p26_task_ledger.jsonl'
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             HF_HUB_DISABLE_TELEMETRY='1',CUDA_VISIBLE_DEVICES='-1',MPLBACKEND='Agg',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for attempt in range(args.retries+1):
        token=task_ledger.acquire_lease(key,ledger,ttl_s=args.timeout+60)
        if attempt:
            # SỬA: P13 terminal states require a fresh fenced attempt first.
            task_ledger.record(key,'RETRYING',ledger,lease=token,stage='P26')
            task_ledger.record(key,'RESTARTED',ledger,lease=token,stage='P26')
            task_ledger.record(key,'RUNNING',ledger,lease=token,stage='P26')
        try:
            receipt=supervise([sys.executable,'-B',str(Path(__file__)),'_worker',str(request)],
                              rss_limit=args.rss_mb*1024**2,timeout=args.timeout,env=env,cwd=ROOT)
            task_ledger.renew_lease(key,token,ledger,ttl_s=args.timeout+60)
        except Exception as error:
            task_ledger.record(key,'FAILED',ledger,lease=token,stage='P26',
                               error='Supervision failed',detail=type(error).__name__)
            return 1
        # Numeric lifecycle evidence only; no raw source/slide identifiers in logs.
        receipt.pop('stdout_tail',None); receipt.pop('stderr_tail',None)
        try:
            atomic_write_json(scratch/f'receipt_{attempt}.json',receipt)
            if receipt['exitcode']==0:
                if args.operation=='build':
                    handle=BankHandle.open(output)
                    from src.utils.artifact_transactions import resolve_generation
                    snapshot=resolve_generation(output)
                    artifacts_members=[output/'CURRENT.json',handle.directory/'inventory.sqlite',handle.directory/'completion.json',
                        handle.directory/'vectors.bin',handle.directory/'mapping.sqlite',handle.directory/'bank.json']
                    for name in ('sources.sqlite','ann.index'):
                        if (handle.directory/name).exists(): artifacts_members.append(handle.directory/name)
                    fingerprints={'input':snapshot.provenance['source_fingerprint'],
                        'config':snapshot.provenance['config_sha256'],'model':snapshot.provenance['model_version']}
                    def validate(paths: list[Path]) -> bool:
                        BankHandle.open(output)
                        return True
                else:
                    artifacts_members=[output,score_lineage_path(output,value['artifact_root'])]
                    proof=json.loads(artifacts_members[1].read_text())
                    fingerprints={'input':proof['feature_sha256'],'model':_hash(proof['identity']),
                        'config':_hash({'request':file_sha256(request),'bank_generation':proof['bank_generation']})}
                    def validate(paths: list[Path]) -> bool:
                        proof=json.loads(paths[1].read_text())
                        return proof['score_sha256']==file_sha256(paths[0])
                task_ledger.complete_task(key,token,artifacts_members,fingerprints=fingerprints,contract='P26-bank-score-v1',
                                          validator=validate,ledger_path=ledger)
        except Exception as error:
            # SỬA: preparation and receipt errors must also terminate the lease.
            task_ledger.record(key,'FAILED',ledger,lease=token,stage='P26',
                               error='Completion proof failed',detail=type(error).__name__)
            return 1
        if receipt['exitcode']==0:
            print(json.dumps({'status':'PASS','receipt':str(scratch/f'receipt_{attempt}.json'),
                              'worker_pid':receipt['worker_pid']}))
            return 0
        task_ledger.record(key,'FAILED',ledger,lease=token,stage='P26',error=receipt['error'],worker_pid=receipt['worker_pid'])
        if attempt<args.retries:
            # Failed selection has a private owner path; restart uses new scratch.
            scratch=Path(value['artifact_root'])/('p26-job-'+uuid.uuid4().hex); scratch.mkdir()
            value['scratch']=str(scratch)
            request=scratch/'request.json'; atomic_write_json(request,value)
    print(json.dumps({'status':'FAILED','receipt':str(scratch/f'receipt_{attempt}.json')}))
    return 1


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_worker':
        try: worker(Path(sys.argv[2]))
        except Exception as error:
            print(json.dumps({'status':'FAILED','error_type':type(error).__name__}))
            raise SystemExit(1)
    else: raise SystemExit(main())
