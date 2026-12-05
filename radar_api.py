"""Read-only artifact serving, local training jobs and personal impact bridge."""
from pathlib import Path
from datetime import datetime,timezone,timedelta,date
import json,threading,hashlib
from concurrent.futures import ThreadPoolExecutor
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field,ConfigDict
from resilience import resilience_report
from engine import profile_plan

STORE=Path(__file__).resolve().parent/'data'/'radar'
POOL=ThreadPoolExecutor(max_workers=1)
LOCK=threading.Lock()
JOB={'state':'idle','message':'No training job running.'}

class NAVRow(BaseModel):
    model_config=ConfigDict(allow_inf_nan=False)
    date:str=Field(min_length=10,max_length=10)
    nav:float=Field(gt=0)
class ImportNAV(BaseModel):
    name:str=Field(min_length=3,max_length=120)
    rows:list[NAVRow]=Field(min_length=650,max_length=8000)
class ImpactInput(BaseModel):
    interval_upper:bool=False
    sigma_multiplier:float=Field(default=1.645,ge=.5,le=3)

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def manifest():
    if not (STORE/'manifest.json').exists():raise HTTPException(503,'Risk models are not trained yet. Run TRAIN_MODELS.bat or use Refresh data.')
    return read_json(STORE/'manifest.json')
def report(code):
    if code not in [x['code'] for x in manifest()['funds']]:raise HTTPException(404,'Unknown dataset')
    return read_json(STORE/f'{code}-report.json')
def progress(message):
    with LOCK:JOB.update(message=message)
def start_job(fn):
    with LOCK:
        if JOB['state']=='running':raise HTTPException(409,'A training job is already running')
        JOB.update(state='running',message='Preparing data and purged model evaluation…',error=None)
    def worker():
        try:
            fn()
            import runpy
            runpy.run_path(str(STORE.parent.parent/'generate_research_report.py'))
            with LOCK:JOB.update(state='complete',message='Data and model artifacts are ready. Reload the selected dataset.',finished=datetime.now(timezone.utc).isoformat())
        except Exception as exc:
            with LOCK:JOB.update(state='failed',message='Training failed; previous artifacts remain available.',error=str(exc))
    POOL.submit(worker)
    return {'state':'running','message':'Training started locally'}

def impact_report(p,r,upper=False,multiplier=1.645,shock_class=None):
    # A scenario transformation, NOT a predicted crash probability or return.
    sigma=r['latest']['high'] if upper else r['latest']['volatility']
    drop=min(80,max(0,sigma*(30/252)**.5*multiplier))
    shock=shock_class(start_month=1,duration=2,income_loss=0,expense_increase=0,medical_cost=0,market_drop=round(drop,4),liquid_access=25,sale_haircut=3)
    result=resilience_report(p,shock)
    plan=profile_plan(p);equity=sum(a['weight'] for a in plan['allocation'][:2])/100
    return {'fund':r['name'],'data_date':r['latest']['date'],'selected_model':r['latest']['selected_model'],'annual_volatility':sigma,'sigma_multiplier':multiplier,'equity_proxy_weight':round(equity*100,3),'initial_exposure_loss':round(plan['investable']*equity*drop/100),'scenario':shock.model_dump(),'result':result,'mapping':'Illustrative one-time equity stress = annualized volatility × sqrt(30/252) × selected sigma multiplier. Selected fund proxies the ENTIRE equity slice; actual holdings and correlations are not inferred. The 30-session forecast is not used as a decades-long volatility assumption. This is not a predicted crash or guaranteed loss. Other asset classes retain original illustrative assumptions.'}

def install_routes(app,current,Shock):
    @app.get('/api/radar')
    def overview():return manifest()

    @app.get('/api/radar/job')
    def job():
        with LOCK:return dict(JOB)

    @app.get('/api/radar/evidence')
    def evidence():
        path=STORE.parent.parent/'docs'/'research-evidence.html'
        if not path.exists():raise HTTPException(404,'Research brief has not been generated. Run generate_research_report.py locally.')
        return FileResponse(path,media_type='text/html')

    @app.get('/api/radar/funds/{code}')
    def fund(code:str):return report(code)

    @app.get('/api/radar/funds/{code}/history')
    def history(code:str):
        report(code)
        import csv
        with (STORE/f'{code}-nav.csv').open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
        return [{'date':x['date'],'nav':float(x['nav'])} for x in rows]

    @app.get('/api/radar/funds/{code}/download/{kind}')
    def download(code:str,kind:str):
        report(code)
        if kind not in ['nav','features','report']:raise HTTPException(404,'Unknown export type')
        ext='json' if kind=='report' else 'csv'
        return FileResponse(STORE/f'{code}-{kind}.{ext}',filename=f'WealthWise-{code}-{kind}.{ext}')

    @app.post('/api/radar/funds/{code}/impact')
    def impact(code:str,options:ImpactInput):return impact_report(current(),report(code),options.interval_upper,options.sigma_multiplier,Shock)

    @app.post('/api/radar/refresh')
    def refresh():
        from ml_pipeline import train_all
        asof=datetime.now(timezone(timedelta(hours=5,minutes=30))).date().isoformat()
        return start_job(lambda:train_all(asof,progress))

    @app.post('/api/radar/import')
    def import_csv(data:ImportNAV):
        from ml_pipeline import clean_rows,train_frame,write_json
        asof=datetime.now(timezone(timedelta(hours=5,minutes=30))).date().isoformat()
        rows=[r.model_dump() for r in data.rows]
        try:frame,quality=clean_rows(rows,asof)
        except ValueError as exc:raise HTTPException(422,str(exc))
        if quality['daily_moves_over_20pct'] or quality['gaps_over_7_days']>10:raise HTTPException(422,'Data-quality gate failed: inspect NAV jumps or long gaps. Import daily growth-plan NAV history, not price/distribution mixtures.')
        code='csv-'+hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:12]
        def task():
            progress('Training your imported NAV dataset; source is user-supplied, not independently verified.')
            STORE.mkdir(parents=True,exist_ok=True)
            frame.to_csv(STORE/f'{code}-nav.csv',index=False)
            source={'provider':'User-supplied CSV (unverified)','url':None,'downloaded_at':datetime.now(timezone.utc).isoformat(),'as_of_cutoff':asof,'sha256':hashlib.sha256(json.dumps(rows).encode()).hexdigest(),'verification':'User responsible for provenance and redistribution permissions; quality checks only.'}
            r=train_frame(code,data.name,frame,quality,source)
            m=manifest() if (STORE/'manifest.json').exists() else {'version':2,'as_of':asof,'funds':[],'errors':[],'data_mode':'Real NAV snapshots and user imports'}
            m['funds']=[f for f in m['funds'] if f['code']!=code]+[{'code':code,'name':data.name,'latest_date':r['latest']['date']}]
            m['generated_at']=datetime.now(timezone.utc).isoformat();write_json(STORE/'manifest.json',m)
        return start_job(task)
