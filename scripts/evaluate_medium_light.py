"""Memory-light adapter to the exact frozen classifier evaluation function.

The archived paper module eagerly imports optional torch although the three
classifiers are scikit-learn models. Disable ONLY that optional import while
loading the paper classes, and execute the unchanged evaluation function AST
from its hash-verified local source. No model setting/data/protocol is altered.
This avoids importing the generator modules into a classical evaluation worker.
"""
from __future__ import annotations
import argparse
import ast
import importlib.abc
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/within_medium_fm_v1'
OLD=ROOT/'artifacts/within_subject_v1'
MODELS=['logreg','svm','rf']


class NoOptionalTorch(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='torch' or fullname.startswith('torch.'):
            raise ModuleNotFoundError('Torch intentionally excluded from classical-only worker')


blocker=NoOptionalTorch();sys.meta_path.insert(0,blocker)
try:
    from run_within_subject import load_data,read_json,metrics
finally:
    sys.meta_path.remove(blocker)
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits
from prepare_reference_pipeline import sha256


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=[0,1],required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    assert 'torch' not in sys.modules,'Unexpected torch dependency in CPU-only worker'
    frozen=read_json(RUN/'frozen_manifest.json');config=frozen['config'];plans=frozen['plans']
    source=ROOT/'scripts/run_within_medium_fm.py'
    assert sha256(source)==frozen['hashes'][str(source)]
    tree=ast.parse(source.read_text(encoding='utf-8'))
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and
               node.name in ['directory','write_json','evaluate_phase']]
    assert len(functions)==3
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),globals())
    if args.check_only:
        schema,six,three=load_data()
        saved=joblib.load(OLD/'six_seconds_trial80/sub-001/fused/logreg.joblib')
        pred=saved['pipeline'].predict(six.loc[saved['fit_ids'],schema['features']['fused']].to_numpy())
        assert len(pred)==48 and 'torch' not in sys.modules
        print('LIGHT ADAPTER PASS: frozen evaluator, archived sklearn pipeline, no torch import',flush=True)
        return
    subjects=sorted({p['participant_id'] for p in plans}); selected=set(subjects[args.worker::2])
    tasks=[p for p in plans if p['participant_id'] in selected]
    start=time.perf_counter()
    for p in tasks:
        while not (directory(p)/'generation_complete.json').exists(): time.sleep(5)
        for phase in ['inner','outer']:
            result=evaluate_phase(p,phase,config)
            print(f"LIGHT_CPU worker{args.worker} {p['protocol']} {p['participant_id']} {phase} {result['seconds']:.1f}s",flush=True)
    write_json(RUN/f'light_worker{args.worker}_complete.json',{'status':'complete',
        'seconds':time.perf_counter()-start,'torch_imported':'torch' in sys.modules,
        'adapter_sha256':sha256(Path(__file__)),'evaluator_sha256':sha256(source)})
    print('WORKER COMPLETE',args.worker,flush=True)


if __name__=='__main__': main()
