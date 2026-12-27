"""Reproducible, grouped holdout + stratified group cross-validation."""
from pathlib import Path
import json
import hashlib
import datetime
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, brier_score_loss, roc_curve)
from sklearn.inspection import permutation_importance
from schema import FEATURES, TARGET, load_data

ROOT=Path(__file__).resolve().parent
SEED=42

def evaluate(estimator, X, y):
    pred=estimator.predict(X)
    prob=estimator.predict_proba(X)[:,list(estimator.classes_).index(1)]
    return dict(accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),
        roc_auc=float(roc_auc_score(y,prob)),brier=float(brier_score_loss(y,prob)),
        confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())

def train():
    path=ROOT/'data'/'placementdata.csv'
    data, raw_count=load_data(path)
    X,y=data[FEATURES],data[TARGET].astype(int)
    # Same input profile always stays in one fold, even when labels disagree.
    groups=pd.util.hash_pandas_object(X,index=False).to_numpy()
    split=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    train_idx,test_idx=next(split.split(X,y,groups))
    Xtr,Xte=X.iloc[train_idx],X.iloc[test_idx]
    ytr,yte=y.iloc[train_idx],y.iloc[test_idx]
    gtr=groups[train_idx]
    assert not set(gtr).intersection(groups[test_idx])
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+1)
    candidates=[
        ("Logistic Regression",Pipeline([("scaler",StandardScaler()),("model",LogisticRegression(max_iter=1500,random_state=SEED))]),{"model__C":[0.1,1,10]}),
        ("Decision Tree",Pipeline([("model",DecisionTreeClassifier(random_state=SEED))]),{"model__max_depth":[3,6,10],"model__min_samples_leaf":[10,30]}),
        ("Random Forest",Pipeline([("model",RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1))]),{"model__max_depth":[6,12],"model__min_samples_leaf":[3,10]}),
        ("Histogram Gradient Boosting",Pipeline([("model",HistGradientBoostingClassifier(random_state=SEED,max_iter=100))]),{"model__max_leaf_nodes":[7,15,31]})
    ]
    results=[]; best=None
    for name,est,grid in candidates:
        search=GridSearchCV(est,grid,cv=cv,scoring={"auc":"roc_auc","f1":"f1","accuracy":"accuracy"},refit="auc",n_jobs=1,error_score="raise")
        search.fit(Xtr,ytr,groups=gtr)
        i=search.best_index_
        res={"name":name,"cv_auc":float(search.best_score_),"cv_auc_std":float(search.cv_results_["std_test_auc"][i]),
             "cv_f1":float(search.cv_results_["mean_test_f1"][i]),"cv_accuracy":float(search.cv_results_["mean_test_accuracy"][i]),"parameters":search.best_params_}
        results.append(res)
        print(name,round(res["cv_auc"],4),flush=True)
        if best is None or search.best_score_>best[0]:
            best=(search.best_score_,name,search.best_estimator_)
    _,name,est=best
    metrics=evaluate(est,Xte,yte)
    baseline=DummyClassifier(strategy="most_frequent").fit(Xtr,ytr)
    baseline_metrics=evaluate(baseline,Xte,yte)
    permutation=permutation_importance(est,Xte,yte,scoring="roc_auc",n_repeats=8,random_state=SEED,n_jobs=1)
    importance=sorted([{"feature":k,"mean":float(v),"std":float(s)} for k,v,s in zip(FEATURES,permutation.importances_mean,permutation.importances_std)],key=lambda x:x["mean"],reverse=True)
    prob=est.predict_proba(Xte)[:,list(est.classes_).index(1)]
    fpr,tpr,_=roc_curve(yte,prob)
    version=hashlib.sha256(path.read_bytes()).hexdigest()[:12]+"-v2"
    report={"model_version":version,"selected_model":name,"sklearn_version":sklearn.__version__,
       "data_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"random_seed":SEED,
       "raw_rows":raw_count,"deduplicated_rows":len(data),"duplicates_removed":raw_count-len(data),
       "unique_profiles":int(len(set(groups))),"train_rows":len(Xtr),"test_rows":len(Xte),
       "train_positive_rate":float(ytr.mean()),"test_positive_rate":float(yte.mean()),"selection_metric":"5-fold grouped CV ROC-AUC",
       "comparison":results,"holdout":metrics,"baseline":baseline_metrics,"importance":importance,
       "reference":{k:float(Xtr[k].median()) for k in FEATURES},
       "ranges":{k:[float(Xtr[k].min()),float(Xtr[k].max())] for k in FEATURES},
       "roc":[[float(a),float(b)] for a,b in zip(fpr,tpr)],
       "limitations":["Historical dataset provenance and representativeness are not independently verified.","Scores are model estimates, not guaranteed outcomes.","Salary training data was not supplied; its original model is preserved but not re-evaluated."]}
    (ROOT/'models').mkdir(exist_ok=True)
    joblib.dump(est,ROOT/'models'/'placement_pipeline.joblib',compress=3)
    (ROOT/'models'/'evaluation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({"best":name,"holdout":metrics,"train":len(Xtr),"test":len(Xte)},indent=2),flush=True)

if __name__=='__main__':
    train()
