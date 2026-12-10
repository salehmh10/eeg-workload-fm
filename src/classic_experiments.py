"""Leakage-controlled classical baselines and conditional Gaussian controls."""
from __future__ import annotations

import itertools
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.svm import SVC


def metrics(y, prediction):
    return {'accuracy':float(accuracy_score(y,prediction)),
            'balanced_accuracy':float(balanced_accuracy_score(y,prediction)),
            'macro_f1':float(f1_score(y,prediction,labels=[0,1,2],average='macro',zero_division=0))}


def subject_mean_metrics(y, prediction, subjects):
    result=[metrics(y[subjects==s],prediction[subjects==s]) for s in sorted(set(subjects))]
    return {key:float(np.mean([row[key] for row in result])) for key in result[0]}


def parameter_grid(model, dimensions, config):
    if model=='svm_rbf':
        return [{'C':c,'gamma':g/dimensions} for c,g in itertools.product(
            config['svm_grid']['C'],config['svm_grid']['gamma_dimension_multipliers'])]
    grid=config['rf_grid']; keys=list(grid)
    return [dict(zip(keys,values)) for values in itertools.product(*(grid[k] for k in keys))]


def classifier(model, params, config):
    if model=='svm_rbf':
        return SVC(kernel='rbf',class_weight='balanced',cache_size=256,**params)
    return RandomForestClassifier(class_weight='balanced',random_state=config['classifier_seed'],
                                  n_jobs=config['rf_jobs_per_worker'],**params)


def choose_classifier(model, x_train, y_train, x_validation, y_validation, validation_subjects, config):
    history=[];best_key=None;best_params=None
    for index,params in enumerate(parameter_grid(model,x_train.shape[1],config)):
        estimator=classifier(model,params,config).fit(x_train,y_train)
        score=subject_mean_metrics(y_validation,estimator.predict(x_validation),validation_subjects)
        history.append({'grid_index':index,'params':params,**score})
        key=(score['balanced_accuracy'],score['macro_f1'],-index)
        if best_key is None or key>best_key:
            best_key=key;best_params=params
    return best_params,history


def matching_anchors(subjects, labels, ratio, seed):
    """Exact requested count; deterministic stratified allocation without test data."""
    if not 0 < ratio <= 1:
        raise ValueError('This control supports augmentation ratios in (0, 1].')
    keys=sorted(set(zip(subjects.tolist(),labels.tolist())))
    groups=[np.flatnonzero((subjects==s)&(labels==c)) for s,c in keys]
    target=int(np.floor(len(labels)*ratio+.5))
    quotas=np.asarray([len(group)*target/len(labels) for group in groups])
    counts=np.floor(quotas).astype(int)
    remainder=target-int(counts.sum())
    ranking=np.argsort(-(quotas-counts),kind='stable')
    counts[ranking[:remainder]]+=1
    rng=np.random.default_rng(seed)
    result=np.concatenate([rng.choice(group,size=int(n),replace=False) for group,n in zip(groups,counts)])
    assert len(result)==target and len(set(result))==target
    return result.astype(np.int64)


def covariance_factor(covariance):
    covariance=(covariance+covariance.T)*.5
    values,vectors=np.linalg.eigh(covariance)
    if values.min() < -1e-8*max(1.,float(np.abs(values).max())):
        raise ValueError('Conditional covariance is not positive semidefinite.')
    return vectors*np.sqrt(np.maximum(values,0))[None,:]


class ConditionalGaussian:
    """Generate EEG only; the corresponding real training eye vector is kept.

    This is a tabular baseline. Clipping ensures bounded features, but does not
    reconstruct all deterministic identities among the original EEG columns.
    """
    def __init__(self, n_eeg, condition_eye):
        self.n_eeg=n_eeg;self.condition_eye=condition_eye

    def fit(self, x, subjects, labels):
        if not np.isfinite(x).all():
            raise ValueError('Training features must be finite.')
        self.minimum_=x[:,:self.n_eeg].min(axis=0)
        self.maximum_=x[:,:self.n_eeg].max(axis=0)
        self.groups_={}
        for subject,label in sorted(set(zip(subjects.tolist(),labels.tolist()))):
            group=x[(subjects==subject)&(labels==label)]
            if len(group)<2: raise ValueError('Need at least two training examples per subject/class.')
            fitted=LedoitWolf().fit(group if self.condition_eye else group[:,:self.n_eeg])
            mean=fitted.location_;cov=fitted.covariance_
            if self.condition_eye:
                cross=cov[:self.n_eeg,self.n_eeg:]
                gain=np.linalg.solve(cov[self.n_eeg:,self.n_eeg:],cross.T).T
                residual=cov[:self.n_eeg,:self.n_eeg]-gain@cross.T
                eye_mean=mean[self.n_eeg:]
            else:
                gain=None;residual=cov;eye_mean=None
            self.groups_[(str(subject),int(label))]={'n':len(group),'shrinkage':float(fitted.shrinkage_),
                'mean':mean[:self.n_eeg],'eye_mean':eye_mean,'gain':gain,'factor':covariance_factor(residual)}
        return self

    def generate(self, x, subjects, labels, anchors, seed):
        # The caller supplies training rows only. No unseen subject is synthesized.
        result=x[anchors].copy()
        noise=np.random.default_rng(seed).normal(size=(len(anchors),self.n_eeg))
        clipped=0;raw_min=0.;raw_max=0.
        selected_subjects=subjects[anchors];selected_labels=labels[anchors]
        for key in sorted(set(zip(selected_subjects.tolist(),selected_labels.tolist()))):
            if key not in self.groups_: raise ValueError(f'Unseen condition {key}')
            mask=(selected_subjects==key[0])&(selected_labels==key[1]);group=self.groups_[key]
            mean=group['mean']
            if self.condition_eye:
                mean=mean+(result[mask,self.n_eeg:]-group['eye_mean'])@group['gain'].T
            draw=mean+noise[mask]@group['factor'].T
            clipped+=int(((draw<self.minimum_)|(draw>self.maximum_)).sum())
            raw_min=min(raw_min,float(draw.min()));raw_max=max(raw_max,float(draw.max()))
            result[mask,:self.n_eeg]=np.clip(draw,self.minimum_,self.maximum_)
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[:,self.n_eeg:],x[anchors,self.n_eeg:])
        return result,{'clipped_eeg_cells':clipped,'total_generated_eeg_cells':len(anchors)*self.n_eeg,
                      'clipped_fraction':clipped/(len(anchors)*self.n_eeg),
                      'preclip_min_z':raw_min,'preclip_max_z':raw_max}


def predict_with_metadata(estimator, x, frame):
    prediction=estimator.predict(x).astype(int)
    matrix=confusion_matrix(frame.class_id.to_numpy(int),prediction,labels=[0,1,2])
    return prediction,metrics(frame.class_id.to_numpy(int),prediction),matrix.tolist()
