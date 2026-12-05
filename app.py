from pathlib import Path
import json
import sqlite3
from contextlib import contextmanager
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from engine import profile_plan, simulate, instruments, explain, METRICS
from resilience import resilience_report
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
app=FastAPI(title='WealthWise AI',version='2.0.0',description='Local wealth planning and explainable ML research; real NAV snapshots are separate from illustrative portfolio assumptions.')

class Profile(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    name:str=Field(default='Pushpendra',min_length=1,max_length=80)
    age:int=Field(default=23,ge=18,le=80)
    income:float=Field(default=75000,ge=0,le=100000000)
    expenses:float=Field(default=30000,ge=0,le=100000000)
    emi:float=Field(default=5000,ge=0,le=100000000)
    savings:float=Field(default=450000,ge=0,le=1000000000)
    dependents:int=Field(default=0,ge=0,le=10)
    tolerance:int=Field(default=3,ge=1,le=5)
    years:int=Field(default=10,ge=1,le=40)
    monthly:float=Field(default=20000,ge=0,le=10000000)
    goal:float=Field(default=5000000,gt=0,le=10000000000)
    goal_name:str=Field(default='Financial freedom',min_length=1,max_length=80)

class Simulation(BaseModel):
    model_config=ConfigDict(allow_inf_nan=False)
    monthly:float=Field(ge=0,le=10000000)
    lump:float=Field(ge=0,le=1000000000)
    years:int=Field(ge=1,le=40)
    rate:float=Field(ge=-20,le=30)
    volatility:float=Field(ge=0,le=60)
    goal:float=Field(gt=0,le=10000000000)
    inflation:float=Field(default=6,ge=0,le=20)

class Question(BaseModel):
    question:str=Field(min_length=1,max_length=1500)

class Shock(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    start_month:int=Field(default=3,ge=1,le=480)
    duration:int=Field(default=6,ge=1,le=24)
    income_loss:float=Field(default=100,ge=0,le=100)
    expense_increase:float=Field(default=0,ge=0,le=100)
    medical_cost:float=Field(default=100000,ge=0,le=100000000)
    market_drop:float=Field(default=25,ge=0,le=80)
    liquid_access:float=Field(default=25,ge=0,le=100)
    sale_haircut:float=Field(default=3,ge=0,le=50)

class SaveShock(BaseModel):
    name:str=Field(min_length=1,max_length=80)
    scenario:Shock

@contextmanager
def db():
    conn=sqlite3.connect(ROOT/'wealthwise.db')
    try:
        conn.execute('CREATE TABLE IF NOT EXISTS profile (id INTEGER PRIMARY KEY, data TEXT NOT NULL)')
        conn.execute('CREATE TABLE IF NOT EXISTS resilience_cases (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, created TEXT NOT NULL, report TEXT NOT NULL)')
        yield conn
        conn.commit()
    finally: conn.close()

def current():
    with db() as c: row=c.execute('SELECT data FROM profile WHERE id=1').fetchone()
    return Profile.model_validate_json(row[0]) if row else Profile()

@app.get('/api/health')
def health(): return {'status':'ok','data_mode':'mixed: real historical NAV research and illustrative portfolio data','storage':'local SQLite; single-user'}

@app.get('/api/dashboard')
def dashboard():
    p=current(); plan=profile_plan(p)
    return {'profile':p.model_dump(),'plan':plan,'simulation':simulate(plan['sip'],plan['investable'],p.years,plan['return'],plan['volatility'],p.goal),'instruments':instruments(),'metrics':METRICS}

@app.put('/api/profile')
def save_profile(p:Profile):
    with db() as c: c.execute('INSERT OR REPLACE INTO profile VALUES (1,?)',(p.model_dump_json(),))
    return dashboard()

@app.post('/api/simulate')
def projection(s:Simulation): return simulate(**s.model_dump())

@app.post('/api/explain')
def explanation(q:Question): return explain(q.question,profile_plan(current()))

@app.get('/api/report')
def report(): return dashboard()

def run_shock(s):
    p=current()
    if s.start_month+s.duration-1 > p.years*12:
        raise HTTPException(status_code=422,detail='The shock must end within your profile investment horizon. Shorten its duration or start it earlier.')
    result=resilience_report(p,s)
    result['profile_snapshot']=p.model_dump()
    result['created_at']=datetime.now(timezone.utc).isoformat()
    return result

@app.post('/api/resilience')
def stress_test(s:Shock):return run_shock(s)

@app.post('/api/resilience/cases')
def save_case(s:SaveShock):
    result=run_shock(s.scenario)
    with db() as c:
        cursor=c.execute('INSERT INTO resilience_cases(name,created,report) VALUES(?,?,?)',(s.name,result['created_at'],json.dumps(result)))
        case_id=cursor.lastrowid
    return {'id':case_id,'name':s.name,'created':result['created_at'],'report':result}

@app.get('/api/resilience/cases')
def cases():
    with db() as c:rows=c.execute('SELECT id,name,created FROM resilience_cases ORDER BY id DESC LIMIT 20').fetchall()
    return [{'id':r[0],'name':r[1],'created':r[2]} for r in rows]

@app.get('/api/resilience/cases/{case_id}')
def load_case(case_id:int):
    with db() as c:row=c.execute('SELECT report FROM resilience_cases WHERE id=?',(case_id,)).fetchone()
    if row is None:raise HTTPException(status_code=404,detail='Saved scenario not found')
    return json.loads(row[0])

DIST=ROOT/'frontend'/'dist'
from radar_api import install_routes
install_routes(app,current,Shock)
from spending_api import install_spending
install_spending(app,db,current,save_profile,Profile)

if DIST.exists():
    app.mount('/assets',StaticFiles(directory=DIST/'assets'),name='assets')
    @app.get('/')
    def home(): return FileResponse(DIST/'index.html')

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
