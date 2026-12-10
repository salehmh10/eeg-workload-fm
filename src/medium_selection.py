"""Exact BA arithmetic implements the declared smaller-ratio-on-ties rule."""
from collections import defaultdict
from fractions import Fraction
import json
import numpy as np


def exact_ratio(records, classifier, arm):
    scores=defaultdict(list)
    for r in records:
        if r['classifier']!=classifier or r['arm'] not in ['real',arm]: continue
        matrix=r['confusion_matrix']
        assert all(sum(row)>0 for row in matrix)
        ba=sum((Fraction(matrix[i][i],sum(matrix[i])) for i in range(3)),Fraction())/3
        scores[r['ratio']].append(ba)
    means={ratio:sum(v,Fraction())/len(v) for ratio,v in scores.items()}
    best=sorted(means,key=lambda ratio:(-means[ratio],ratio))[0]
    return float(best),{str(k):str(v) for k,v in means.items()}


def refresh_selection(result, run):
    cache={};corrected=[];decisions=[];selected=[]
    for old in result['selected']:
        key=(old['protocol'],old['participant_id'])
        if key not in cache:
            cache[key]=json.loads((run/key[0]/key[1]/'inner/classification_complete.json').read_text())['records']
        ratio,scores=exact_ratio(cache[key],old['classifier'],old['arm'])
        row=old.copy()
        if ratio!=old['selected_ratio']:
            matching=[r for r in result['outer_classifier_records'] if
                      r['protocol']==key[0] and r['participant_id']==key[1] and
                      r['classifier']==old['classifier'] and
                      r['arm']==('real' if ratio==0 else old['arm']) and r['ratio']==ratio]
            assert len(matching)==(1 if ratio==0 else 3)
            row.update(selected_ratio=ratio,**{m:float(np.mean([r[m] for r in matching]))
                       for m in ['accuracy','balanced_accuracy','macro_f1']})
            corrected.append({'protocol':key[0],'participant_id':key[1], 'classifier':old['classifier'],
                              'arm':old['arm'],'float_selected_ratio':old['selected_ratio'],'exact_selected_ratio':ratio})
        selected.append(row)
        decisions.append({'protocol':key[0],'participant_id':key[1],'classifier':old['classifier'],
                          'arm':old['arm'],'selected_ratio':ratio,'inner_mean_BA_exact_fractions':scores})
    result['selected']=selected
    result['selection_arithmetic']='Exact rational balanced accuracy from inner confusion counts; smaller ratio on exact ties.'
    return corrected,decisions
