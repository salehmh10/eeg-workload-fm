"""Create subject-level comparisons and portable mixed-training datasets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from run_within_medium_fm import ROOT, RUN, REPORT, read_json, write_json, sha256
from run_within_subject import load_data
from medium_selection import refresh_selection


def paired(a,b):
    d=np.asarray(a)-np.asarray(b)
    rng=np.random.default_rng(42)
    ci=np.quantile(rng.choice(d,(10000,len(d)),replace=True).mean(1),[.025,.975])
    return {'difference_pp':float(100*d.mean()),'ci95_pp':(100*ci).tolist(),
            'wilcoxon_p':float(wilcoxon(d).pvalue) if np.any(abs(d)>1e-12) else 1.,
            'improved_subjects':int((d>1e-12).sum()),'subjects':len(d)}


def holm(rows, field='wilcoxon_p'):
    order=sorted(range(len(rows)),key=lambda i:rows[i][field]);lower=0.
    for rank,i in enumerate(order):
        lower=max(lower,min(1.,(len(rows)-rank)*rows[i][field]))
        rows[i]['holm_p']=lower


def export_datasets(config,plans):
    schema,six,three=load_data(); columns=schema['features']['fused']
    output=ROOT/'data/synthetic'/config['run_id'];records=[]
    for protocol in config['protocols']:
        data=six if protocol=='six_seconds_trial80' else three
        for seed in config['seeds']:
            for ratio in config['ratios']:
                parts=[]
                for p in [p for p in plans if p['protocol']==protocol]:
                    fit=data.loc[p['train_ids']]
                    real=fit[columns].copy().reset_index(drop=True)
                    real.insert(0,'anchor_sample_id',fit.index.to_numpy())
                    real.insert(0,'row_type','real');real.insert(0,'class_id',fit.class_id.to_numpy())
                    real.insert(0,'participant_id',p['participant_id']);real.insert(0,'sample_id',fit.index.to_numpy())
                    with np.load(RUN/protocol/p['participant_id']/'outer'/f'seed{seed}'/'pools.npz') as pool:
                        n=int(np.floor(len(fit)*ratio+.5))
                        fake=pd.DataFrame(pool['fm'][:n],columns=columns)
                        fake.insert(0,'anchor_sample_id',pool['anchor_ids'][:n])
                        fake.insert(0,'row_type','synthetic_eeg_real_eye')
                        fake.insert(0,'class_id',pool['labels'][:n])
                        fake.insert(0,'participant_id',p['participant_id'])
                        fake.insert(0,'sample_id',[f"fm_{protocol}_{p['participant_id']}_seed{seed}_{i:04d}" for i in range(n)])
                    parts.extend([real,fake])
                out=pd.concat(parts,ignore_index=True)
                path=output/protocol/f'seed{seed}'/f'train_real_plus_{ratio:g}x_fm.tsv.gz'
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists(): out.to_csv(path,sep='\t',index=False,compression={'method':'gzip','mtime':0})
                # Readback assures usable files with exact counts and unique row IDs.
                replay=pd.read_csv(path,sep='\t',float_precision='round_trip');assert len(replay)==len(out) and replay.sample_id.is_unique
                assert not set(replay.sample_id)&set(i for p in plans if p['protocol']==protocol for i in p['test_ids'])
                assert replay.columns.tolist()==out.columns.tolist()
                np.testing.assert_array_equal(replay.class_id,out.class_id)
                np.testing.assert_allclose(replay[columns],out[columns],rtol=1e-12,atol=1e-15,equal_nan=True)
                records.append({'protocol':protocol,'seed':seed,'ratio':ratio,
                    'real_rows':int(out.row_type.eq('real').sum()),
                    'synthetic_rows':int(out.row_type.ne('real').sum()),'total_rows':len(out),
                    'path':str(path),'sha256':sha256(path)})
    write_json(output/'manifest.json',{'files':records,'feature_columns':columns,'target_column':'class_id',
        'group_column':'participant_id',
        'warning':'Each file concatenates 12 independently fitted within-person training sets for convenience. Classifiers were fitted per person; do not fit pooled classifiers and label them the same experiment. Seeds are replicate datasets, never merged together.',
        'test_data':'Original real held-out rows in frozen_manifest.json; no test rows included here.',
        'synthetic_definition':'153 generated/reconstructed EEG features paired with 22 observed training eye features.'})
    return records


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    frozen=read_json(RUN/'frozen_manifest.json');config=frozen['config'];plans=frozen['plans']
    result=read_json(REPORT/'results.json');assert result['status']=='complete'
    corrections,decisions=refresh_selection(result,RUN)
    write_json(REPORT/'results.json',result)
    audit_path=REPORT/'selection_audit.json'
    if audit_path.exists():
        previous=read_json(audit_path).get('roundoff_tie_corrections',[])
        for correction in previous:
            if correction not in corrections: corrections.append(correction)
    write_json(audit_path,{'status':'PASS','decisions_checked':len(decisions),
        'roundoff_tie_corrections':corrections,'decisions':decisions,
        'selection_source_sha256':sha256(ROOT/'src/medium_selection.py')})
    pd.DataFrame(result['selected']).to_csv(REPORT/'selected_ratios.tsv',sep='\t',index=False)
    df=pd.DataFrame(result['outer_classifier_records'])
    per=df.groupby(['protocol','classifier','arm','ratio','participant_id'],as_index=False)[['accuracy','balanced_accuracy','macro_f1']].mean()
    comparisons=[]
    for protocol in config['protocols']:
        for model in ['logreg','svm','rf']:
            base=per[(per.protocol==protocol)&(per.classifier==model)]
            for ratio in config['ratios']:
                fm=base[(base.arm=='fm')&(base.ratio==ratio)].set_index('participant_id').sort_index()
                for reference in ['real','duplicate','gaussian']:
                    ref=base[(base.arm==reference)&(base.ratio==(0 if reference=='real' else ratio))].set_index('participant_id').sort_index()
                    assert fm.index.equals(ref.index)
                    comparisons.append({'protocol':protocol,'classifier':model,'ratio':ratio,'reference':reference,
                                        **paired(fm.balanced_accuracy,ref.balanced_accuracy)})
    for reference in ['real','duplicate','gaussian']:
        holm([r for r in comparisons if r['reference']==reference])
    selected=pd.DataFrame(result['selected']); selected_summary=[];selected_pairs=[]
    for key,g in selected.groupby(['protocol','classifier','arm']):
        row=dict(zip(['protocol','classifier','arm'],key))
        row.update({m:float(g[m].mean()) for m in ['accuracy','balanced_accuracy','macro_f1']})
        row['ratio_counts']={str(k):int(v) for k,v in g.selected_ratio.value_counts().sort_index().items()}
        selected_summary.append(row)
        if key[2]=='fm':
            baseline=per[(per.protocol==key[0])&(per.classifier==key[1])&(per.arm=='real')].set_index('participant_id').sort_index()
            fm=g.set_index('participant_id').sort_index()
            selected_pairs.append({'protocol':key[0],'classifier':key[1],**paired(fm.balanced_accuracy,baseline.balanced_accuracy)})
    holm(selected_pairs)
    diagnostics=[];times=[];epochs=[]
    for p in plans:
        r=read_json(RUN/p['protocol']/p['participant_id']/'generation_complete.json')
        for x in r['records']:
            times.append(x['training']['seconds'])
            if x['phase']=='inner': epochs.append(x['training']['selected_epochs'])
            diagnostics.append({'protocol':p['protocol'],'participant_id':p['participant_id'],'seed':x['seed'],
                'phase':x['phase'],'clipped_base_fraction':x['fm']['base_clipped_fraction'],
                **x['nearest_neighbor'],**x.get('eye_validation',{})})
    write_json(REPORT/'paired_comparisons.json',{'fixed_ratios':comparisons,'selected_ratio':selected_pairs,
        'statistics':'Seed-average per person. Paired subject bootstrap 10000 draws, pointwise 95% CI. Two-sided Wilcoxon with Holm over 24 ratios/models/protocols separately per reference; selected FM has a separate 6-test family. Exploratory reused test cohort; no confirmatory claims.'})
    write_json(REPORT/'selected_summary.json',selected_summary)
    write_json(REPORT/'generation_diagnostics.json',{'records':diagnostics,'training_seconds_sum':sum(times),
        'selected_epochs_min_median_max':[int(min(epochs)),float(np.median(epochs)),int(max(epochs))]})
    exports=export_datasets(config,plans)
    summary=pd.DataFrame(result['summary'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    colors={'fm':'#245eaa','duplicate':'#848e95','gaussian':'#d99a35'}
    for i,protocol in enumerate(config['protocols']):
        for j,model in enumerate(['logreg','svm','rf']):
            ax=axes[i,j];sub=summary[(summary.protocol==protocol)&(summary.classifier==model)]
            real=float(sub[sub.arm=='real'].balanced_accuracy.iloc[0])*100
            ax.axhline(real,color='#333333',linestyle='--',label='Real only')
            for arm in config['arms']:
                g=sub[sub.arm==arm].sort_values('ratio')
                ax.plot(g.ratio,100*g.balanced_accuracy,marker='o',color=colors[arm],label=arm.upper())
            ax.set_title(('6 s' if i==0 else '3 s, grouped trials')+' | '+model.upper())
            ax.set_xticks(config['ratios']);ax.grid(alpha=.18)
            if j==0: ax.set_ylabel('Balanced accuracy (%)')
            if i==1: ax.set_xlabel('Synthetic / real training rows')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Within-person EEG + eye: real held-out test, 12 people, 3 generator seeds',fontsize=12)
    fig.tight_layout();fig.savefig(REPORT/'ratio_comparison.png',dpi=180);fig.savefig(REPORT/'ratio_comparison.pdf');plt.close(fig)
    audit=read_json(REPORT/'independent_audit.json') if (REPORT/'independent_audit.json').exists() else {'status':'pending'}
    lines=['MEDIUM CONDITIONAL FLOW MATCHING - COMPLETED EXPERIMENT','',
        'New generation was performed. EEG features are synthetic; eye conditions come from real training rows.',
        'Model: FiLM ResMLP, 3 blocks, width256, 1,123,242 parameters. 144 fresh neural fits (72 inner + 72 final).',
        'Final models: 12 people x 2 segmentations x 3 seeds = 72. No old pretrained generator reused.',
        'Separate classifiers per person. EEG153 + eye22, no ECG. Trials grouped in BOTH segmentations.',
        'Split: existing 80/20 outer split; inner 80/20 split of outer training for epoch/ratio tuning.',
        'Final generator refits on outer80%, including earlier validation rows, for the internally chosen epochs.',
        'Every outer test row stays real and excluded from all training and anchor selection.',
        'Classifier hyperparameters fixed from previous real-only inner CV; preprocessing fitted on real fit rows only.',
        'Metrics average seeds within person, then average the 12 people equally. Ratios mean synthetic/real.',
        '0.5x and integer counts use round-half-up per person. 3x is N real plus 3N synthetic, total4N.',
        '', 'FIXED-RATIO RESULTS (percent)',
        'Protocol | Classifier | Synthetic/real | Accuracy | Balanced accuracy | Macro-F1']
    for protocol in config['protocols']:
        for model in ['logreg','svm','rf']:
            sub=summary[(summary.protocol==protocol)&(summary.classifier==model)&summary.arm.isin(['real','fm'])].sort_values('ratio')
            for r in sub.itertuples():
                lines.append(f'{protocol} | {model} | {r.ratio:g} | {100*r.accuracy:.2f} | {100*r.balanced_accuracy:.2f} | {100*r.macro_f1:.2f}')
    lines+=['','INTERNALLY SELECTED RATIOS (include zero; not chosen by test performance)']
    for r in selected_summary:
        if r['arm']=='fm': lines.append(f"{r['protocol']} {r['classifier']}: BA {100*r['balanced_accuracy']:.2f}%; ratio counts {r['ratio_counts']}")
    lines+=['','PAIRED FM VS REAL-ONLY (BA percentage points; pointwise 95% CI; Holm-adjusted p)']
    for r in comparisons:
        if r['reference']=='real': lines.append(f"{r['protocol']} {r['classifier']} ratio{r['ratio']:g}: {r['difference_pp']:+.2f}, CI{r['ci95_pp']}, Holm p={r['holm_p']:.4f}, {r['improved_subjects']}/12 improved")
    lines+=['','COUNTS PER GENERATOR SEED']
    for r in exports:
        if r['seed']==11: lines.append(f"{r['protocol']} ratio{r['ratio']:g}: {r['real_rows']} real + {r['synthetic_rows']} synthetic = {r['total_rows']} train rows across 12 separate models")
    lines+=['','COMPARISONS AND LIMITATIONS',
        'Previous within-person real-only predictions replay exactly. The new comparison changes augmentation, not the outer split.',
        'Historical LOSO generators tested unseen people; their scores cannot be treated as like-for-like improvements here.',
        'Reference Booth et al. (2026), Bioengineering13(7)820: 6s within-person fused RF BA63.5%, Macro-F1 60.1%.',
        'Paper fusion includes ECG and different eye/QC/cohort details; our EEG+eye RF is not an exact paper replication.',
        'Paper 3s within-person EEG-only logistic regression BA71.8% used a different overlapping-window setup.',
        'Our 3s test is separated by parent trial and uses EEG+eye; do not claim to beat/miss the paper on identical conditions.',
        'Paper: https://www.mdpi.com/2306-5354/13/7/820',
        'Small per-person data, previously inspected outer cohort, and fixed upstream unlabeled calibration remain limitations.',
        'Subject embedding is constant within each fit. Conditioning input alone does not establish gaze fidelity.',
        'Only 15 deterministic ratios are enforced; feature synthesis is not raw EEG waveform synthesis.',
        'Fixed-ratio maxima are descriptive. Use selected-ratio results to assess a strategy that did not select on outer test scores.',
        'Duplication and Gaussian controls, all three metrics, CIs, diagnostics, and selected ratios are in adjacent JSON/TSV reports.',
        f"Independent audit: {audit['status']}",
        'Portable combined training sets: data/synthetic/within_medium_fm_v1/ (24 gzip TSV files and manifest).',
        'These exports concatenate per-person sets for convenience; the reported classifiers were fitted separately.',
        'Research/architecture evidence and source access limitations: research_decision.txt.']
    (REPORT/'completion_report_en.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Report and',len(exports),'mixed-training datasets exported. Audit:',audit['status'])


if __name__=='__main__': main()
