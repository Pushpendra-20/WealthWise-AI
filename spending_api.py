import json,sqlite3
from datetime import datetime,timezone
from fastapi import HTTPException
from fastapi.responses import Response
from pydantic import BaseModel,Field
from spending import analyze,demo_csv,CATEGORIES

class StatementInput(BaseModel):
    csv_text:str=Field(min_length=10,max_length=1800000)
    name:str=Field(default='My statement',min_length=1,max_length=100)
    coverage_start:str|None=None
    coverage_end:str|None=None
class Correction(BaseModel):
    row_id:str=Field(max_length=15)
    category:str
class Coverage(BaseModel):
    start:str
    end:str
class ApplyProfile(BaseModel):
    coverage_confirmed:bool=False
    review_confirmed:bool=False

def install_spending(app,db,current,save_profile,Profile):
    def tables(c):
        c.execute('CREATE TABLE IF NOT EXISTS statements (id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL,csv_text TEXT NOT NULL,created TEXT NOT NULL,start TEXT,end TEXT)')
        c.execute('CREATE TABLE IF NOT EXISTS spending_corrections (key TEXT PRIMARY KEY,category TEXT NOT NULL)')
    def load(statement_id):
        with db() as c:
            tables(c);row=c.execute('SELECT name,csv_text,created,start,end FROM statements WHERE id=?',(statement_id,)).fetchone()
            overrides=dict(c.execute('SELECT key,category FROM spending_corrections').fetchall())
        if row is None:raise HTTPException(404,'Statement not found')
        try:r=analyze(row[1],overrides,row[3],row[4])
        except ValueError as exc:raise HTTPException(422,str(exc))
        r.update(id=statement_id,name=row[0],created=row[2]);return r
    @app.get('/api/spending/demo')
    def demo():return Response(demo_csv(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="WealthWise-synthetic-statement.csv"'})
    @app.get('/api/spending/latest')
    def latest():
        with db() as c:
            tables(c);row=c.execute('SELECT id FROM statements ORDER BY id DESC LIMIT 1').fetchone()
        return load(row[0]) if row else None
    @app.post('/api/spending/import')
    def upload(s:StatementInput):
        with db() as c:
            tables(c);overrides=dict(c.execute('SELECT key,category FROM spending_corrections').fetchall())
            try:analyze(s.csv_text,overrides,s.coverage_start,s.coverage_end)
            except ValueError as exc:raise HTTPException(422,str(exc))
            cur=c.execute('INSERT INTO statements(name,csv_text,created,start,end) VALUES(?,?,?,?,?)',(s.name,s.csv_text,datetime.now(timezone.utc).isoformat(),s.coverage_start,s.coverage_end));statement_id=cur.lastrowid
        return load(statement_id)
    @app.get('/api/spending/{statement_id}')
    def get(statement_id:int):return load(statement_id)
    @app.put('/api/spending/{statement_id}/correction')
    def correct(statement_id:int,s:Correction):
        r=load(statement_id);row=next((x for x in r['rows'] if x['id']==s.row_id),None)
        if row is None:raise HTTPException(404,'Transaction not found')
        if s.category not in CATEGORIES:raise HTTPException(422,'Unknown category')
        if row['direction']=='credit' and s.category not in ['Income','Transfers']:raise HTTPException(422,'Credits can be Income or Transfers. Use Transfers for refunds/reimbursements; review before applying income.')
        if row['direction']=='debit' and s.category=='Income':raise HTTPException(422,'A debit cannot be earned income')
        if not row['key']:raise HTTPException(422,'Description has no usable text to remember')
        with db() as c:c.execute('INSERT OR REPLACE INTO spending_corrections VALUES(?,?)',(row['key'],s.category))
        return load(statement_id)
    @app.put('/api/spending/{statement_id}/coverage')
    def coverage(statement_id:int,s:Coverage):
        r=load(statement_id)
        from spending import monthly_summary
        try:monthly_summary(r['rows'],s.start,s.end)
        except ValueError as exc:raise HTTPException(422,str(exc))
        with db() as c:c.execute('UPDATE statements SET start=?,end=? WHERE id=?',(s.start,s.end,statement_id))
        return load(statement_id)
    @app.post('/api/spending/{statement_id}/apply')
    def apply(statement_id:int,s:ApplyProfile):
        if not s.coverage_confirmed or not s.review_confirmed:raise HTTPException(422,'Confirm statement coverage and reviewed categories before applying this proposal.')
        r=load(statement_id)
        if not r['monthly']['complete_months']:raise HTTPException(422,'At least one fully covered calendar month is required')
        if any(row['category']=='Needs review' for row in r['rows']):raise HTTPException(422,'Categorize every unrecognized credit before treating it as income or transfer.')
        a=r['monthly']['average'];p=current().model_dump();p.update(income=a['income'],expenses=a['expenses'],emi=a['emi'])
        try:updated=Profile.model_validate(p)
        except ValueError:raise HTTPException(422,'Calculated values exceed supported financial-profile limits. Review the statement before applying.')
        return save_profile(updated)
    @app.delete('/api/spending/{statement_id}')
    def delete(statement_id:int):
        load(statement_id)
        with db() as c:c.execute('DELETE FROM statements WHERE id=?',(statement_id,))
        return {'deleted':True,'note':'Statement deleted. Separately remembered category corrections remain until cleared.'}
    @app.delete('/api/spending/corrections/all')
    def clear_corrections():
        with db() as c:tables(c);c.execute('DELETE FROM spending_corrections')
        return {'cleared':True}
