#!/usr/bin/env python3
"""Source-trained rabbit/cow models attributed on the complete pig test set.
Reuses the native EIG implementation; source normalization and source output order
are explicit. Exact stages are the default; optional approximate rabbit 8/16-cell mapping is explicit. Resumable, with a lock.
"""
from pathlib import Path
import sys, argparse, json, time, os, fcntl, traceback
P=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(P/'Smart'),str(P/'Smart/downstream_analysis')]
import numpy as np
import torch
import motif_analysis as eig
from cross_test import canonical_stage, infer_common_stages


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-model',choices=['rabbit','cow'],required=True)
    p.add_argument('--output-dir',type=Path,default=P/'results/Smart/cross_species/EIG_on_pig')
    p.add_argument('--device',default='cuda:1')
    p.add_argument('--include-approximate-stages',action='store_true',help='Rabbit 8-cell -> pig 5-8cells and rabbit 16-cell -> pig ~16cells; marked approximate')
    p.add_argument('--worker-id',help='Unique runtime worker identifier; does not alter scientific configuration')
    p.add_argument('--worker-stages',nargs='+',help='Disjoint subset of stage-group directory names assigned to this worker')
    p.add_argument('--stages',nargs='+',help='Canonical data-stage labels; default all exact common stages')
    p.add_argument('--backgrounds',type=int,default=25)
    p.add_argument('--ig-steps',type=int,default=26)
    p.add_argument('--ig-internal-batch-size',type=int,default=2)
    p.add_argument('--save-every',type=int,default=5)
    p.add_argument('--max-sites',type=int,default=0,help='0=all pig test TSSs; use a separate output directory for smoke tests')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.worker_id and not a.worker_id.replace('_','').replace('-','').isalnum():p.error('Invalid worker identifier')
    if a.worker_stages and not a.worker_id:p.error('--worker-stages requires --worker-id')
    if min(a.backgrounds,a.ig_internal_batch_size,a.save_every)<1 or a.ig_steps<2 or a.max_sites<0:p.error('Invalid positive integer settings')
    a.window=1000;a.seed=23;a.attribution_method='eig';a.attribution_mode='full-model'
    a.verify_puffin_sites=3;a.puffin_atol=.05;a.puffin_rtol=.005
    a.puffin_checkpoint=P/'data/external/puffin_D.pth'
    return a


def context(a):
    target='pig';data=P/'data/Smart/pig/input_data'
    source_dir=P/'data/Smart'/a.source_model/'input_data'
    checkpoint=P/'results/Smart'/a.source_model/'best_model.pt'
    stats=source_dir/'puffin_train_channel_stats.npz'
    for f in [data/'test_data_2114bp.npz',data/'test_puffin_d_features_2114bp.npz',source_dir/'train_data_2114bp.npz',checkpoint,checkpoint.parent/'config.json',stats,a.puffin_checkpoint]:
        if not f.is_file():raise FileNotFoundError(f)
    target_labels=eig.read_stage_labels(data,'test')
    source_labels=eig.read_stage_labels(source_dir,'train')
    output_labels=eig.read_model_stage_labels(checkpoint,source_labels)
    common=infer_common_stages([target_labels,source_labels])
    mapping={s:(s,'exact') for s in common}
    if a.include_approximate_stages and a.source_model=='rabbit':mapping.update({'5-8cells':('8-cell','approximate'),'~16cells':('16-cell','approximate')})
    requested=tuple(a.stages) if a.stages else tuple(canonical_stage(s) for s in target_labels if canonical_stage(s) in mapping)
    if len(set(requested))!=len(requested) or not set(requested)<=set(mapping):raise ValueError(f'Requested {requested}; available mappings are {mapping}')
    groups={canonical_stage(label):group for group,label in eig.STAGE_MAP[target].items()}
    selected={groups[s]:dict(data_stage=s,model_stage=mapping[s][0],stage_alignment=mapping[s][1],data_index=eig.stage_indices(target_labels,(s,),target)[0],model_index=eig.stage_indices(output_labels,(mapping[s][0],),a.source_model)[0]) for s in requested}
    fasta=eig.get_config(target).chromosomes_dir(P/'data/Smart')
    if not fasta.is_dir():raise FileNotFoundError(fasta)
    with np.load(data/'test_data_2114bp.npz') as z:n_total=len(z['center'])
    c=dict(species=target,source_species=a.source_model,source_statistics=stats,data_dir=data,fasta_dir=fasta,checkpoint=checkpoint,data_stages=target_labels,model_stages=output_labels,selected=selected)
    spec=dict(source_species=a.source_model,target_species=target,n_total_test_sites=n_total,n_sites=min(a.max_sites,n_total) if a.max_sites else n_total,uses_all_test_sites=a.max_sites==0,selected=selected,source_model_output_order=list(output_labels),pig_data_stage_order=list(target_labels),source_checkpoint=str(checkpoint),source_checkpoint_sha256=eig.sha256(checkpoint),source_statistics=str(stats),source_statistics_sha256=eig.sha256(stats),source_model_config_sha256=eig.sha256(checkpoint.parent/'config.json'),puffin_checkpoint=str(a.puffin_checkpoint),puffin_checkpoint_sha256=eig.sha256(a.puffin_checkpoint),test_input=str(data/'test_data_2114bp.npz'),test_input_sha256=eig.sha256(data/'test_data_2114bp.npz'),backgrounds=a.backgrounds,ig_steps=a.ig_steps,seed=a.seed,window=a.window,attribution_mode='full-model',target='source_model_predicted_log_total_count',background_policy='Same pig test index and pig stage-group seed as native pig EIG; 25 dinucleotide shuffles',context_policy='Fixed pig genomic 100-kb flanks; central 2114 bp varies through both DNA and dynamic Puffin-D branches')
    return c,spec,stats


def write_quality_summary(a,c):
    rows=[]
    for group,stage in c['selected'].items():
        root=a.output_dir/'pig'/group
        progress=root/'attribution_progress.json'
        if not progress.exists():continue
        meta=json.loads(progress.read_text())
        if not meta.get('complete'):continue
        cols=json.loads((root/'eig_completeness_columns.json').read_text())
        qc=np.load(root/'eig_completeness.npy',mmap_mode='r')
        h=np.load(root/'hypothetical_contribs.npy',mmap_mode='r')
        if not np.isfinite(qc).all():raise FloatingPointError('Non-finite completed EIG diagnostics')
        for start in range(0,len(h),512):
            if not np.isfinite(h[start:start+512]).all():raise FloatingPointError('Non-finite completed EIG scores')
        delta=np.abs(qc[:,cols.index('completeness_delta')])
        diff=np.abs(qc[:,cols.index('expected_count_difference')])
        relative=delta/np.maximum(diff,1e-8)
        rows.append(dict(source=a.source_model,target='pig',stage_group=group,model_stage=stage['model_stage'],pig_stage=stage['data_stage'],stage_alignment=stage['stage_alignment'],n_sites=len(h),finite=True,median_abs_delta=float(np.median(delta)),median_relative_abs_delta=float(np.median(relative)),fraction_relative_gt_01_and_abs_gt_001=float(np.mean((relative>.1)&(delta>.01)))))
    eig.atomic_json(a.output_dir/'quality_summary.json',rows)


def main():
    a=parse();torch.set_num_threads(2)
    c,spec,stats=context(a)
    assigned=a.worker_stages or list(c['selected'])
    if len(set(assigned))!=len(assigned) or not set(assigned)<=set(c['selected']):raise ValueError('Worker stage assignment is invalid')
    print(json.dumps(spec,indent=2),flush=True)
    print('Worker stages:',assigned,flush=True)
    if a.check_only:return
    a.output_dir=a.output_dir.resolve()/f'{a.source_model}_to_pig'
    a.output_dir.mkdir(parents=True,exist_ok=True)
    suffix='_'+a.worker_id if a.worker_id else ''
    with (a.output_dir/f'worker{suffix}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (a.output_dir/'metadata.lock').open('a') as metadata_lock:
            fcntl.flock(metadata_lock,fcntl.LOCK_EX)
            config=a.output_dir/'run_config.json'
            if config.exists() and json.loads(config.read_text())!=spec:raise ValueError('Existing attribution configuration differs; use a different output directory')
            eig.atomic_json(config,spec)
        status=a.output_dir/f'worker_status{suffix}.json'
        state=dict(pid=os.getpid(),source=a.source_model,target='pig',device=a.device,worker_id=a.worker_id,assigned_stages=assigned,started_at=time.strftime('%Y-%m-%d %H:%M:%S'),complete=False)
        eig.atomic_json(status,state)
        try:
            arrays=eig.load_test_arrays(c,a.max_sites);eig.validate_window(arrays,a.window)
            with (a.output_dir/'metadata.lock').open('a') as metadata_lock:
                fcntl.flock(metadata_lock,fcntl.LOCK_EX)
                eig.prepare_common_inputs(a.output_dir/'pig',arrays,a.window)
            shape=eig.ModelShape((int(arrays.dna.shape[1]),arrays.input_size),(int(arrays.puffin.shape[1]),arrays.output_size),(len(c['model_stages']),arrays.output_size))
            device=torch.device(a.device)
            model,_=eig.load_source_model(c['checkpoint'],len(c['model_stages']),shape,device)
            model.requires_grad_(False)
            mean,std=eig.load_training_statistics(stats,device)
            puff=eig.load_puffin_model(a.puffin_checkpoint,device)
            genome=eig.GenomeWindowCache(c['fasta_dir'])
            for group in assigned:
                with (a.output_dir/f'stage_{group}.lock').open('a') as stage_lock:
                    # Misconfigured overlapping worker assignments fail instead of corrupting arrays.
                    fcntl.flock(stage_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    state.update(current_stage=group,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'));eig.atomic_json(status,state)
                    eig.explain_stage(a,c,arrays,model,mean,std,puff,genome,spec['puffin_checkpoint_sha256'],group)
                with (a.output_dir/'quality_summary.lock').open('a') as quality_lock:
                    fcntl.flock(quality_lock,fcntl.LOCK_EX)
                    write_quality_summary(a,c)
            state.update(complete=True,finished_at=time.strftime('%Y-%m-%d %H:%M:%S'));eig.atomic_json(status,state)
            print('All assigned cross-species EIG stages completed.',flush=True)
        except BaseException:
            state.update(error=traceback.format_exc(),updated_at=time.strftime('%Y-%m-%d %H:%M:%S'));eig.atomic_json(status,state);raise

if __name__=='__main__':main()
