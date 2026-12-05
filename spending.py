"""Local transaction intelligence. Synthetic text training, real user CSV inputs.

No transaction descriptions leave the local application. Scores are model
probabilities, not calibrated financial confidence or fraud probabilities.
"""
import csv,io,re,json,calendar,hashlib
from decimal import Decimal,InvalidOperation
from datetime import date,datetime
from collections import Counter,defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score,classification_report
from sklearn.ensemble import IsolationForest

PATTERNS={
 'Groceries':['bigbasket grocery','blinkit vegetables','dmart supermarket','reliance fresh produce','zepto daily essentials','local kirana groceries','more supermarket rice','fresh vegetables market','nature basket groceries','milk eggs bread shop'],
 'Food & dining':['swiggy food delivery','zomato restaurant order','cafe coffee sandwich','pizza hut dinner','dominos pizza lunch','restaurant meal bill','canteen lunch snacks','bakery cake pastry','dining restaurant payment','coffee shop breakfast'],
 'Transport':['uber cab ride','ola taxi trip','rapido bike ride','metro recharge travel','indian oil petrol','bharat petroleum fuel','irctc train ticket','bus pass transport','shell fuel station','airport taxi fare'],
 'Shopping':['amazon online purchase','flipkart shopping','myntra clothing','ajio fashion order','croma electronics','decathlon sports purchase','meesho clothing order','shoe store footwear','retail garment store','electronics mobile purchase'],
 'Housing':['monthly house rent','landlord apartment rent','flat rental payment','housing society maintenance','room rent owner','accommodation hostel rent','property maintenance fee','apartment lease payment','residential rent transfer','building society charges'],
 'Utilities':['electricity bill power','airtel broadband recharge','jio mobile recharge','gas cylinder utility','water board bill','bsnl internet payment','tata power bill','piped gas bill','telephone utility bill','municipal water payment'],
 'Health':['apollo pharmacy medicine','medplus prescription','hospital medical bill','diagnostic lab test','dental clinic fee','doctor consultation','netmeds medicines','health clinic treatment','pharmacy tablets purchase','pathology blood test'],
 'Education':['college tuition fees','university semester fees','udemy online course','coursera learning subscription','school education fee','textbook academic purchase','exam registration fees','coaching institute tuition','training course payment','student admission fees'],
 'Entertainment':['netflix streaming subscription','spotify music subscription','prime video membership','pvr cinema tickets','hotstar entertainment subscription','bookmyshow movie ticket','gaming membership fee','youtube premium streaming','movie theatre tickets','music streaming plan'],
 'Income':['monthly salary employer','payroll company credit','freelance invoice received','stipend university credit','consulting service income','salary disbursement company','wages employer payment','professional invoice income','employer remuneration credit','internship stipend received'],
 'Transfers':['self transfer savings account','own account fund transfer','transfer to friend','family support transfer','upi peer payment','account to account transfer','personal transfer sibling','wallet topup self','internal bank transfer','friend repayment received'],
 'Investments':['mutual fund sip purchase','zerodha investment deposit','groww mutual fund purchase','fixed deposit opening','nps contribution investment','ppf deposit savings','equity share investment','recurring deposit installment','index fund purchase','broker investment transfer'],
 'Loan / EMI':['home loan emi installment','personal loan repayment','car loan monthly emi','education loan installment','bajaj finance emi','loan principal interest payment','mortgage monthly repayment','consumer loan installment','bank loan emi payment','vehicle finance repayment'],
 'Other':['miscellaneous debit adjustment','bank service charge','atm cash withdrawal','annual debit card fee','payment adjustment debit','misc expense unknown','cash withdrawal branch','account service fee','unidentified transaction debit','bank processing charge']}
CATEGORIES=list(PATTERNS)
def normalize(text):
    text=re.sub(r'\b\S+@\S+\b',' ',text.lower())
    text=re.sub(r'\d+',' ',text)
    return ' '.join(re.findall(r'[^\W\d_]+',text,flags=re.UNICODE))[:180]
def train_classifier():
    train=[];labels=[];test=[];truth=[]
    for category,phrases in PATTERNS.items():
        for phrase in phrases[:8]:
            for prefix in ['','upi payment ','bank transaction ']:train.append(prefix+phrase);labels.append(category)
        for phrase in phrases[8:]:test.append(phrase);truth.append(category)
    clf=make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,sublinear_tf=True),LogisticRegression(C=8,max_iter=1200,random_state=42))
    clf.fit(train,labels);pred=clf.predict(test)
    metrics={'macro_f1':round(float(f1_score(truth,pred,average='macro')),4),'train_rows':len(train),'test_rows':len(test),'categories':len(CATEGORIES),'test_predictions':[{'description':t,'actual':y,'predicted':p} for t,y,p in zip(test,truth,pred)],'per_category':classification_report(truth,pred,output_dict=True,zero_division=0),'source':'Manually authored synthetic merchant phrases. Last two merchant phrases per category held out; variants of held-out phrases are absent from training. Not evaluated on real bank-labelled transactions.','method':'Character 3–5-gram TF-IDF + logistic regression. Probabilities are uncalibrated model scores. Corrections are exact normalized-description overrides, not online model retraining.'}
    return clf,metrics
CLASSIFIER,METRICS=train_classifier()
ALIASES={'date':['date','transaction date','txn date','value date'],'description':['description','narration','particulars','transaction details','details','remarks'],'amount':['amount','signed amount','transaction amount'],'type':['type','transaction type','dr cr','debit credit'],'debit':['debit','withdrawal','withdrawal amt','withdrawals','debit amount'],'credit':['credit','deposit','deposit amt','deposits','credit amount']}
def header_key(text):return ' '.join(re.findall(r'[a-z]+',str(text).lower()))
def amount(value):
    raw=str(value or '').strip()
    if raw in ['','-']:return 0
    raw=raw.replace('₹','').replace('INR','').replace(',','').strip()
    if raw.startswith('(') and raw.endswith(')'):raw='-'+raw[1:-1]
    try:d=Decimal(raw)
    except InvalidOperation:raise ValueError('Invalid money amount')
    if not d.is_finite() or abs(d)>Decimal('1000000000') or d.as_tuple().exponent < -2:raise ValueError('Amounts need finite values with at most two decimal places')
    return int(d*100)
def parse_date(value):
    for fmt in ['%Y-%m-%d','%d-%m-%Y','%d/%m/%Y','%d %b %Y']:
        try:return datetime.strptime(str(value).strip(),fmt).date()
        except ValueError:pass
    raise ValueError('Use YYYY-MM-DD or DD-MM-YYYY dates')
def parse_csv(text,today=None):
    today=today or date.today()
    stream=csv.DictReader(io.StringIO(text.lstrip('\ufeff')))
    if not stream.fieldnames:raise ValueError('CSV is empty')
    mapping={key:next((h for h in stream.fieldnames if header_key(h) in names),None) for key,names in ALIASES.items()}
    if not mapping['date'] or not mapping['description'] or not (mapping['amount'] or mapping['debit'] and mapping['credit']):raise ValueError('CSV needs date, description and signed amount; alternatively use debit and credit columns.')
    rows=[];rejected=[];seen=Counter()
    for number,row in enumerate(stream,start=2):
        if number>5001:raise ValueError('Maximum 5,000 transactions per statement')
        try:
            d=parse_date(row[mapping['date']]);description=str(row[mapping['description']] or '').strip()
            if not description or len(description)>300:raise ValueError('Description must contain 1–300 characters')
            if d>today or d.year<2000:raise ValueError('Date must be between 2000 and today')
            if mapping['debit'] and mapping['credit']:
                debit=amount(row[mapping['debit']]);credit=amount(row[mapping['credit']])
                if debit<0 or credit<0 or debit and credit:raise ValueError('Use only one positive debit or credit per row')
                cents=credit-debit
            else:
                cents=amount(row[mapping['amount']])
                kind=str(row.get(mapping['type'],'') or '').strip().lower()
                if kind:
                    if kind in ['dr','debit','expense','withdrawal']:cents=-abs(cents)
                    elif kind in ['cr','credit','income','deposit']:
                        if cents<0:raise ValueError('Negative amount conflicts with credit type')
                    else:raise ValueError('Type must be debit/credit or DR/CR')
            if cents==0:raise ValueError('Zero amount')
            signature=f'{d.isoformat()}|{description.lower()}|{cents}';seen[signature]+=1
            # Keep legitimate same-day identical payments; mark, never auto-delete.
            rows.append({'id':f'r{number}','date':d.isoformat(),'description':description,'cents':cents,'amount':cents/100,'direction':'credit' if cents>0 else 'debit','duplicate_candidate':seen[signature]>1,'key':normalize(description) or 'exact-'+hashlib.sha256(description.encode()).hexdigest()})
        except (ValueError,TypeError,KeyError) as exc:rejected.append({'row':number,'reason':str(exc)})
    if not rows:raise ValueError('No valid transaction rows. Check dates, columns and amount signs.')
    rows.sort(key=lambda r:(r['date'],r['id']))
    return rows,{'columns':mapping,'valid_rows':len(rows),'rejected_rows':rejected,'duplicate_candidates':sum(r['duplicate_candidate'] for r in rows),'sign_convention':'Negative amounts are debits; positive amounts are credits unless a recognized type or debit/credit columns specify direction.'}

def classify(rows,overrides=None):
    overrides=overrides or {}
    prob=CLASSIFIER.predict_proba([r['key'] or r['description'] for r in rows]);classes=CLASSIFIER.classes_
    for row,p in zip(rows,prob):
        i=int(np.argmax(p));category=str(classes[i]);confidence=float(p[i]);source='ML model'
        if row['key'] in overrides:category=overrides[row['key']];confidence=1;source='Your correction'
        # Credit/debit direction is hard evidence; do not invent earned income.
        if row['direction']=='credit' and (category not in ['Income','Transfers'] or confidence<.5):
            category='Needs review';source='Credit-direction guardrail'
        if row['direction']=='debit' and category=='Income':category='Other';source='Debit-direction guardrail'
        row.update(category=category,confidence=round(confidence,4),category_source=source,needs_review=category=='Needs review' or confidence<.5)
    return rows

def unusual(rows):
    debits=[r for r in rows if r['cents']<0]
    for r in rows:r.update(anomaly_score=0,alerts=[])
    model_enabled=len(debits)>=20
    if model_enabled:
        counts=Counter(r['key'] for r in debits)
        matrix=np.array([[np.log1p(-r['cents']/100),date.fromisoformat(r['date']).weekday()/6,date.fromisoformat(r['date']).day/31,1/counts[r['key']]] for r in debits])
        forest=IsolationForest(n_estimators=120,contamination='auto',random_state=42,n_jobs=1).fit(matrix)
        score=-forest.score_samples(matrix)
        for r,s in zip(debits,score):
            r['anomaly_score']=round(float(s),4)
            if s>=.65:r['alerts'].append('Isolation Forest: unusual amount/timing/description frequency in this statement')
    if debits:
        amounts=np.array([-r['cents']/100 for r in debits]);med=float(np.median(amounts));mad=float(np.median(np.abs(amounts-med)))
        threshold=max(med*5,med+6*max(mad,1),5000)
        for r in debits:
            if -r['cents']/100>threshold:r['alerts'].append(f'Large debit versus this statement: above INR {threshold:,.0f} review threshold')
    for r in rows:
        if r['duplicate_candidate']:r['alerts'].append('Possible repeated entry: same date, description and amount; both rows retained')
    # Possible subscriptions need >=3 monthly-like payments, stable amounts.
    groups=defaultdict(list)
    for r in debits:
        if r['key']:groups[r['key']].append(r)
    recurring=[]
    for key,items in groups.items():
        if len(items)<3:continue
        days=[date.fromisoformat(r['date']).toordinal() for r in items];gaps=np.diff(days)
        values=np.array([-r['cents']/100 for r in items]);mean=float(values.mean())
        if np.all((gaps>=25)&(gaps<=35)) and (float(values.max()-values.min())/max(mean,1)<=.1):
            recurring.append({'description':items[-1]['description'],'monthly_amount':round(mean,2),'payments':len(items),'category':items[-1]['category'],'label':'Possible monthly recurring payment; not a confirmed subscription'})
    return {'isolation_forest_enabled':model_enabled,'debit_samples':len(debits),'alert_count':sum(bool(r['alerts']) for r in rows),'recurring':recurring,'method':'Isolation Forest is unsupervised and fitted to this statement, with no fraud labels or validated fraud accuracy. Fixed score >=0.65 plus separate large-payment and duplicate heuristics. Review alerts can be legitimate; no automatic fraud decisions.'}

def monthly_summary(rows,start=None,end=None):
    first=date.fromisoformat(start or rows[0]['date']);last=date.fromisoformat(end or rows[-1]['date'])
    if first>last:raise ValueError('Coverage start must be before end')
    if first.year<2000 or last>date.today():raise ValueError('Coverage dates must be between 2000 and today')
    if any(not first<=date.fromisoformat(r['date'])<=last for r in rows):raise ValueError('Statement coverage must include every imported transaction')
    if (last.year-first.year)*12+last.month-first.month>120:raise ValueError('Maximum coverage is ten years')
    months=[];year,month=first.year,first.month
    while (year,month)<=(last.year,last.month):
        begin=date(year,month,1);finish=date(year,month,calendar.monthrange(year,month)[1]);key=f'{year:04}-{month:02}'
        sub=[r for r in rows if r['date'].startswith(key)]
        income=sum(r['cents'] for r in sub if r['cents']>0 and r['category']=='Income')
        expense=-sum(r['cents'] for r in sub if r['cents']<0 and r['category'] not in ['Transfers','Investments','Loan / EMI'])
        emi=-sum(r['cents'] for r in sub if r['cents']<0 and r['category']=='Loan / EMI')
        months.append({'month':key,'income':income/100,'expenses':expense/100,'emi':emi/100,'surplus':(income-expense-emi)/100,'complete':first<=begin and last>=finish})
        month+=1
        if month==13:year+=1;month=1
    complete=[m for m in months if m['complete']]
    averages={k:round(sum(m[k] for m in complete)/len(complete),2) if complete else None for k in ['income','expenses','emi','surplus']}
    return {'months':months,'complete_months':len(complete),'average':averages,'coverage_start':first.isoformat(),'coverage_end':last.isoformat(),'method':'Averages use wholly covered calendar months, including zero-transaction months. Coverage dates are user-declared, not inferred proof of a complete bank export. Transfers, investments and loan payments are separated from living expenses; only Income-category credits count as income. Refunds/reimbursements require review and can be marked Transfers to exclude them.'}

def analyze(text,overrides=None,start=None,end=None):
    rows,quality=parse_csv(text);classify(rows,overrides);alerts=unusual(rows);summary=monthly_summary(rows,start,end)
    categories=[]
    for category in CATEGORIES+['Needs review']:
        amount_total=-sum(r['cents'] for r in rows if r['cents']<0 and r['category']==category)/100
        if amount_total:categories.append({'category':category,'amount':round(amount_total,2)})
    return {'rows':rows,'quality':quality,'alerts':alerts,'monthly':summary,'categories':sorted(categories,key=lambda x:-x['amount']),'totals':{'credits':sum(r['cents'] for r in rows if r['cents']>0)/100,'debits':-sum(r['cents'] for r in rows if r['cents']<0)/100,'net':sum(r['cents'] for r in rows)/100,'needs_review':sum(r['needs_review'] for r in rows)},'classifier':METRICS,'category_options':CATEGORIES,'privacy':'Statement stays in this local SQLite application; no external categorization API. Local files are not encrypted by this prototype.'}

def demo_csv():
    out=io.StringIO();w=csv.writer(out);w.writerow(['date','description','amount'])
    for month in [8,9,10]:
        for day,desc,value in [(1,'monthly salary employer',75000),(3,'monthly house rent',-18000),(5,'bigbasket grocery',-3500),(8,'airtel broadband recharge',-999),(10,'uber cab ride',-650),(12,'swiggy food delivery',-850),(15,'mutual fund sip purchase',-10000),(17,'netflix streaming subscription',-499),(20,'apollo pharmacy medicine',-750),(22,'dmart supermarket',-1800),(25,'cafe coffee sandwich',-300),(27,'home loan emi installment',-5000)]:
            w.writerow([f'2026-{month:02}-{day:02}',desc,value])
    w.writerow(['2026-10-28','electronics mobile purchase',-65000])
    w.writerow(['2026-10-29','self transfer savings account',20000])
    w.writerow(['2026-10-30','unknown credit ref xyz',1250])
    w.writerow(['2026-10-12','swiggy food delivery',-850])
    return out.getvalue()
