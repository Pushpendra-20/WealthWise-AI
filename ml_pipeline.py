"""Real NAV -> causal features -> purged temporal evaluation -> SHAP.

Run locally with train_models.py. JSON artifacts are safe to serve offline;
joblib files are local training outputs only and are never uploaded by users.
"""
from pathlib import Path
from datetime import datetime, timezone, date
import hashlib,json,math,os,urllib.request,csv,io
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import TimeSeriesSplit
import joblib

ROOT=Path(__file__).resolve().parent
STORE=ROOT/'data'/'radar'
CODES=['122639','118955','120503','120716','120586']
HORIZON=30
FEATURES=['volatility_10','volatility_30','volatility_60','return_5','return_20','return_60','drawdown_60','downside_30','vol_ratio','nav_vs_ma60']
LABELS=['10-session volatility','30-session volatility','60-session volatility','5-session return','20-session return','60-session return','60-session drawdown','30-session downside deviation','Short/long volatility ratio','NAV versus 60-session average']

def clean_rows(rows,asof):
    records=[];invalid=0;future=0
    for row in rows:
        try:
            raw=str(row['date']);d=datetime.strptime(raw,'%d-%m-%Y').date() if len(raw)>2 and raw[2]=='-' else date.fromisoformat(raw)
            nav=float(row['nav'])
            if not math.isfinite(nav) or nav<=0:raise ValueError('nonpositive NAV')
            if d>date.fromisoformat(asof):future+=1;continue
            records.append((d.isoformat(),nav))
        except (ValueError,KeyError,TypeError):invalid+=1
    frame=pd.DataFrame(records,columns=['date','nav'])
    before=len(frame)
    if before:
        # Conflicting duplicates are rejected rather than silently choosing a NAV.
        if frame.groupby('date')['nav'].nunique().max()>1:raise ValueError('Conflicting NAV values for the same date')
        frame=frame.drop_duplicates('date').sort_values('date').reset_index(drop=True)
    if len(frame)<650:raise ValueError('At least 650 valid distinct dated NAV observations are required')
    gaps=pd.to_datetime(frame.date).diff().dt.days
    jumps=np.abs(np.diff(np.log(frame.nav.to_numpy())))
    quality={'raw_rows':len(rows),'valid_rows':len(frame),'invalid_rows':invalid,'duplicates_removed':before-len(frame),'future_rows_excluded':future,'gaps_over_7_days':int((gaps>7).sum()),'daily_moves_over_20pct':int((jumps>np.log(1.2)).sum()),'date_start':frame.date.iloc[0],'date_end':frame.date.iloc[-1], 'imputed_rows':0}
    return frame,quality

def features(frame):
    f=frame.copy();nav=f.nav.astype(float)
    log=np.log(nav).diff()
    for w in [10,30,60]:f[f'volatility_{w}']=log.rolling(w).std(ddof=1)*np.sqrt(252)*100
    for w in [5,20,60]:f[f'return_{w}']=(nav/nav.shift(w)-1)*100
    f['drawdown_60']=(nav/nav.rolling(60).max()-1)*100
    f['downside_30']=np.minimum(log,0).pow(2).rolling(30).mean().pow(.5)*np.sqrt(252)*100
    f['vol_ratio']=f.volatility_10/f.volatility_60.clip(lower=.00001)
    f['nav_vs_ma60']=(nav/nav.rolling(60).mean()-1)*100
    # At t use returns t+1 .. t+30, never t's backward window.
    f['target']=log.rolling(HORIZON).std(ddof=1).shift(-HORIZON)*np.sqrt(252)*100
    f['label_end']=f.date.shift(-HORIZON)
    return f.replace([np.inf,-np.inf],np.nan)

def splits(n):
    # Last 20% is untouched test, previous 20% calibration, 60% development.
    a=int(n*.6);b=int(n*.8)
    if a-HORIZON<150 or b-a-HORIZON<50:raise ValueError('Insufficient history after purging target overlap')
    return np.arange(a-HORIZON),np.arange(a,b-HORIZON),np.arange(b,n)

def models():
    return {'Random forest':RandomForestRegressor(n_estimators=100,max_depth=5,min_samples_leaf=12,random_state=42,n_jobs=1),
            'Gradient boosting':GradientBoostingRegressor(n_estimators=90,max_depth=2,min_samples_leaf=12,learning_rate=.04,loss='huber',random_state=42)}

def metric(y,pred):
    return {'mae':round(float(mean_absolute_error(y,pred)),4),'rmse':round(float(np.sqrt(mean_squared_error(y,pred))),4),'r2':round(float(r2_score(y,pred)),4)}

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def train_frame(code,name,frame,quality,source):
    import shap
    allf=features(frame)
    labelled=allf.dropna(subset=FEATURES+['target']).reset_index(drop=True)
    train,cal,test=splits(len(labelled))
    x=labelled[FEATURES].to_numpy();y=labelled.target.to_numpy()
    # Choose the deployed estimator by development walk-forward MAE only.
    scores={key:[] for key in ['Historical baseline',*models()]}
    fold_report=[]
    for k,(tr,va) in enumerate(TimeSeriesSplit(n_splits=3,gap=HORIZON).split(train)):
        actual_train=train[tr];actual_val=train[va]
        fold={'fold':k+1,'train_end':labelled.date.iloc[actual_train[-1]],'train_label_end':labelled.label_end.iloc[actual_train[-1]],'validation_start':labelled.date.iloc[actual_val[0]],'validation_end':labelled.date.iloc[actual_val[-1]]}
        assert fold['train_label_end']<fold['validation_start']
        base=labelled.volatility_30.iloc[actual_val].to_numpy()
        scores['Historical baseline'].append(float(mean_absolute_error(y[actual_val],base)))
        for key,model in models().items():
            model.fit(x[actual_train],y[actual_train]);pr=model.predict(x[actual_val]);scores[key].append(float(mean_absolute_error(y[actual_val],pr)))
        fold_report.append(fold)
    selected=min(scores,key=lambda key:np.mean(scores[key]))
    fitted=models()
    for model in fitted.values():model.fit(x[train],y[train])
    predictions={'Historical baseline':labelled.volatility_30.to_numpy()}
    predictions.update({key:model.predict(x) for key,model in fitted.items()})
    # Separate residual radius per model; no test residuals calibrate intervals.
    radii={}
    for key,pred in predictions.items():
        residual=np.abs(y[cal]-pred[cal]);level=min(1,math.ceil((len(residual)+1)*.9)/len(residual))
        radii[key]=float(np.quantile(residual,level,method='higher'))
    metrics=[]
    for key,pred in predictions.items():
        radius=radii[key];lo=np.maximum(0,pred[test]-radius);hi=pred[test]+radius
        spaced=test[::HORIZON]
        metrics.append({'model':key,**metric(y[test],pred[test]),'validation_mae':round(float(np.mean(scores[key])),4),'fold_mae':[round(s,4) for s in scores[key]],'coverage':round(float(np.mean((y[test]>=lo)&(y[test]<=hi)))*100,2),'interval_width':round(float(np.mean(hi-lo)),3),'nonoverlap_mae':round(float(mean_absolute_error(y[spaced],pred[spaced])),4),'nonoverlap_n':len(spaced),'selected':key==selected})
    latest=allf.dropna(subset=FEATURES).iloc[-1]
    latest_x=latest[FEATURES].to_numpy(dtype=float).reshape(1,-1)
    values={key:float(model.predict(latest_x)[0]) for key,model in fitted.items()}
    values['Historical baseline']=float(latest.volatility_30)
    best_ml=min(fitted,key=lambda key:np.mean(scores[key]))
    # Explain the actual frozen model used in evaluation, not a different refit.
    explanations={}
    for key,model in fitted.items():
        explainer=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent')
        phi=np.asarray(explainer.shap_values(latest_x)).reshape(-1)
        base=float(np.asarray(explainer.expected_value).reshape(-1)[0])
        assert abs(base+float(phi.sum())-values[key])<1e-5
        explanations[key]={'base_value':round(base,6),'prediction':round(values[key],6),'contributions':[{'feature':f,'label':label,'value':round(float(latest[f]),6),'contribution':round(float(v),6)} for f,label,v in zip(FEATURES,LABELS,phi)],'method':'Exact TreeSHAP, tree_path_dependent; associations, not economic causes.'}
        sample=test[::max(1,len(test)//60)][:60]
        global_phi=np.abs(np.asarray(explainer.shap_values(x[sample]))).mean(axis=0)
        explanations[key]['global_importance']=[{'feature':f,'label':label,'mean_abs_shap':round(float(v),6)} for f,label,v in zip(FEATURES,LABELS,global_phi)]
        explanations[key]['global_sample_rows']=len(sample)
    predicted=values[selected]
    train_features=x[train];train_min=np.quantile(train_features,.01,axis=0);train_max=np.quantile(train_features,.99,axis=0)
    drift=[LABELS[i] for i,v in enumerate(latest_x[0]) if v<train_min[i] or v>train_max[i]]
    test_rows=[]
    for i in test[::max(1,len(test)//180)]:
        row={'date':labelled.date.iloc[i],'actual':round(float(y[i]),4)}
        row.update({key:round(float(pred[i]),4) for key,pred in predictions.items()})
        row.update({'low':round(max(0,float(predictions[selected][i])-radii[selected]),4),'high':round(float(predictions[selected][i])+radii[selected],4)})
        test_rows.append(row)
    train_end=labelled.date.iloc[train[-1]]
    info={'code':code,'name':name,'source':source,'quality':quality,'feature_names':FEATURES,'feature_labels':dict(zip(FEATURES,LABELS)),
          'latest':{'date':str(latest.date),'nav':float(latest.nav),'selected_model':selected,'best_ml_model':best_ml,'volatility':round(predicted,4),'low':round(max(0,predicted-radii[selected]),4),'high':round(predicted+radii[selected],4),'predictions':{k:round(v,4) for k,v in values.items()},'historical_volatility':round(float(latest.volatility_30),4),'risk_band':'Elevated' if predicted>=20 else 'Moderate' if predicted>=12 else 'Lower','drift_features':drift},
          'metrics':metrics,'folds':fold_report,'explanations':explanations,'test_predictions':test_rows,
          'split':{'labelled_rows':len(labelled),'train_rows':len(train),'calibration_rows':len(cal),'test_rows':len(test),'purged_rows':2*HORIZON,'train_start':labelled.date.iloc[train[0]],'train_end':train_end,'train_label_end':labelled.label_end.iloc[train[-1]],'calibration_start':labelled.date.iloc[cal[0]],'calibration_end':labelled.date.iloc[cal[-1]],'calibration_label_end':labelled.label_end.iloc[cal[-1]],'test_start':labelled.date.iloc[test[0]],'test_end':labelled.date.iloc[test[-1]],'test_label_end':labelled.label_end.iloc[test[-1]]},
          'target':'Annualized standard deviation of log NAV returns over the next 30 available NAV observations (252-session annualization). NAV observations approximate trading sessions; dates remain visible.',
          'model_policy':'Estimator selected using 3 purged expanding-window validation folds in development data. Frozen model fitted only to development training rows. Separate calibration and untouched test. No refit on test; deployment uses this same frozen estimator.',
          'interval_policy':'90% nominal absolute-residual intervals from calibration only. Overlapping targets and temporal dependence invalidate an unconditional coverage guarantee; empirical held-out coverage is reported.',
          'parameters':{k:m.get_params() for k,m in fitted.items()}}
    assert info['split']['train_label_end']<info['split']['calibration_start']
    assert info['split']['calibration_label_end']<info['split']['test_start']
    STORE.mkdir(parents=True,exist_ok=True)
    joblib.dump({'models':fitted,'features':FEATURES,'selected':selected},STORE/f'{code}-models.joblib')
    labelled.to_csv(STORE/f'{code}-features.csv',index=False)
    write_json(STORE/f'{code}-report.json',info)
    return info

def train_download(code,asof):
    if code not in CODES:raise ValueError('Unsupported scheme code')
    url=f'https://api.mfapi.in/mf/{code}'
    req=urllib.request.Request(url,headers={'User-Agent':'WealthWiseAI/2.0 educational research'})
    raw=urllib.request.urlopen(req,timeout=25).read()
    data=json.loads(raw)
    frame,quality=clean_rows(data['data'],asof)
    # Avoid projecting through suspicious/discontinuous data silently.
    if quality['daily_moves_over_20pct'] or quality['gaps_over_7_days']>10:
        raise ValueError('Data-quality gate failed; inspect large NAV jumps or long gaps before modeling')
    STORE.mkdir(parents=True,exist_ok=True)
    source={'provider':'MFapi.in (third-party mutual fund NAV API; not an official AMFI endpoint)','url':url,'downloaded_at':datetime.now(timezone.utc).isoformat(),'as_of_cutoff':asof,'sha256':hashlib.sha256(raw).hexdigest(),'metadata':data['meta'],'official_reference':'https://www.amfiindia.com/net-asset-value/nav-download','verification':'API metadata and chronological NAV validation; not independently reconciled against every official AMFI record.'}
    result=train_frame(code,data['meta']['scheme_name'],frame,quality,source)
    (STORE/f'{code}-raw.json').write_bytes(raw)
    frame.to_csv(STORE/f'{code}-nav.csv',index=False)
    return result

def train_all(asof,progress=print,offline=False):
    results=[];errors=[]
    previous=json.loads((STORE/'manifest.json').read_text(encoding='utf-8')) if (STORE/'manifest.json').exists() else {'funds':[]}
    codes=[r['code'] for r in previous['funds']] if offline else list(CODES)
    for code in codes:
        try:
            progress(f'Downloading and evaluating {code}')
            if offline:
                old=json.loads((STORE/f'{code}-report.json').read_text(encoding='utf-8'))
                raw_frame=pd.read_csv(STORE/f'{code}-nav.csv')
                frame,quality=clean_rows(raw_frame.to_dict('records'),asof)
                report=train_frame(code,old['name'],frame,quality,old['source'])
            else:report=train_download(code,asof)
            results.append({'code':code,'name':report['name'],'latest_date':report['latest']['date']})
            progress(f"Completed {code}: {report['latest']['selected_model']} selected")
        except Exception as exc:
            errors.append({'code':code,'error':str(exc)});progress(f'{code}: {exc}')
            old=next((r for r in previous['funds'] if r['code']==code),None)
            if old and (STORE/f'{code}-report.json').exists():results.append({**old,'cached_after_refresh_error':True})
    # Keep user imports when refreshing the bundled provider universe.
    if not offline:results.extend(r for r in previous['funds'] if r['code'].startswith('csv-'))
    if not results:raise RuntimeError('No datasets passed training: '+str(errors))
    manifest={'version':2,'as_of':asof,'generated_at':datetime.now(timezone.utc).isoformat(),'funds':results,'errors':errors,'data_mode':'Real historical NAV snapshots via third-party API; portfolio defaults remain illustrative.'}
    write_json(STORE/'manifest.json',manifest)
    return manifest
