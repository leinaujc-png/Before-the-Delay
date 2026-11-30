"""Chronological model comparison. Do not tune on the 2025 test set."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, brier_score_loss, confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SCHEDULE = ['Reporting_Airline','Dest','scheduled_departure_hour','DayOfWeek','Month','CRSElapsedTime','Distance']
WEATHER = ['temperature_2m','precipitation','wind_speed_10m','wind_gusts_10m','weather_code']
CATEGORICAL = ['Reporting_Airline','Dest','DayOfWeek','Month','weather_code']


def scores(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(roc_auc=roc_auc_score(y,p), average_precision=average_precision_score(y,p),
        precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0), brier=brier_score_loss(y,p), tn=tn,fp=fp,fn=fn,tp=tp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='ORD_project/ORD_model_data.csv')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    train, val, test = (df[df.split.eq(s)].copy() for s in ['train','validation','test'])
    for frame in [train,val,test]:
        if set(frame.Delayed.unique()) != {0,1}:
            raise ValueError('Every split must contain both outcome classes.')
    if train[WEATHER].isna().all().any():
        raise ValueError('At least one core weather feature has no training data; inspect forecast coverage.')
    fitted = {}
    for feature_set, cols in [('schedule',SCHEDULE),('schedule_weather',SCHEDULE+WEATHER)]:
        cat = [c for c in cols if c in CATEGORICAL]
        num = [c for c in cols if c not in cat]
        for name, estimator in [('logistic',LogisticRegression(max_iter=1000)),
            ('forest',RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=5,n_jobs=-1,random_state=42))]:
            prep = ColumnTransformer([
                ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
                ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
            pipe = Pipeline([('prep',prep),('model',estimator)])
            pipe.fit(train[cols],train.Delayed)
            fitted[f'{name}_{feature_set}'] = (pipe,cols)
    prior = train.Delayed.mean()
    def predict(frame):
        result = {'baseline':np.full(len(frame),prior)}
        result.update({name:pipe.predict_proba(frame[cols])[:,1] for name,(pipe,cols) in fitted.items()})
        return result
    val_probs = predict(val)
    # Select by validation ROC-AUC; tune only the chosen model's decision threshold on validation.
    selected = max(fitted, key=lambda n: roc_auc_score(val.Delayed,val_probs[n]))
    threshold = max(np.arange(.05,1,.05), key=lambda t:f1_score(val.Delayed,val_probs[selected]>=t,zero_division=0))
    rows = []
    for split, frame, probs in [('validation',val,val_probs),('test',test,predict(test))]:
        for name, p in probs.items():
            rows.append(dict(split=split,model=name,threshold=.5,**scores(frame.Delayed,p,.5)))
            if name == selected:
                rows.append(dict(split=split,model=name+'_selected',threshold=threshold,**scores(frame.Delayed,p,threshold)))
    result = pd.DataFrame(rows)
    result.to_csv(out/'model_metrics.csv',index=False)
    print(f'Selected on validation: {selected}, threshold={threshold:.2f}')
    print(result.to_string(index=False))
    # Calibration data and subgroup performance for selected model.
    p = predict(test)[selected]
    audit = test[['Reporting_Airline','Dest','Delayed']].copy()
    audit['probability'] = p
    audit['predicted'] = (p>=threshold).astype(int)
    audit['correct'] = audit.predicted.eq(audit.Delayed)
    audit['probability_bin'] = pd.cut(p, bins=np.linspace(0,1,11),include_lowest=True)
    audit.groupby('probability_bin',observed=True).agg(flights=('Delayed','size'),observed_rate=('Delayed','mean'),mean_prediction=('probability','mean')).to_csv(out/'calibration.csv')
    for col in ['Reporting_Airline','Dest']:
        audit.groupby(col).agg(flights=('Delayed','size'),observed_rate=('Delayed','mean'),mean_prediction=('probability','mean'),accuracy=('correct','mean')).to_csv(out/f'model_by_{col}.csv')

if __name__ == '__main__':
    main()
