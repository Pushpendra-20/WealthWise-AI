"""Reproducible educational finance engines; all instrument data is synthetic."""
import math
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score

ASSETS = ['Indian equity', 'Equity mutual funds', 'Debt funds', 'Fixed deposits', 'Gold']
RETURNS = np.array([.12, .105, .065, .067, .075])
VOL = np.array([.22, .17, .045, .005, .14])
CORR = np.array([[1,.85,.1,0,.05],[.85,1,.15,0,.05],[.1,.15,1,.1,.05],[0,0,.1,1,0],[.05,.05,.05,0,1]])
COV = CORR * np.outer(VOL, VOL)

def synthetic_models():
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 1, (1800, 5))
    score = x @ np.array([.18,.18,.25,.14,.25])
    labels = np.digitize(score, [.4, .6])
    a,b,c,d = train_test_split(x, labels, test_size=.25, random_state=42)
    clf = DecisionTreeClassifier(max_depth=5, random_state=42).fit(a,c)
    features = rng.uniform(0,1,(1600,4))
    # A constructed target, not real future market returns.
    target = 100*(.35*features[:,0]+.3*features[:,1]+.2*(1-features[:,2])+.15*features[:,3])
    u,v,y,z = train_test_split(features,target,test_size=.25,random_state=42)
    ranker = RandomForestRegressor(n_estimators=80,max_depth=7,random_state=42,n_jobs=1).fit(u,y)
    return clf,ranker,{'risk_accuracy':round(accuracy_score(d,clf.predict(b)),3),'ranking_mae':round(mean_absolute_error(z,ranker.predict(v)),3),'training_source':'Synthetic training data; metrics only measure recovery of constructed rules, not real-world predictive performance.'}

CLASSIFIER,RANKER,METRICS = synthetic_models()

def profile_plan(p):
    surplus = max(0,p.income-p.expenses-p.emi)
    capacity = min(1,surplus/max(p.income,1))
    x = [[max(0,(80-p.age)/62),capacity,min(p.years/15,1),1-min(p.dependents/5,1),(p.tolerance-1)/4]]
    category = int(CLASSIFIER.predict(x)[0])
    # Protect short-term goals and households without investment capacity.
    if p.years <= 2 or surplus == 0: category=0
    label = ['Conservative','Balanced','Growth'][category]
    cap = [.25,.55,.8][category]
    aversion = [9,4,1.8][category]
    result = minimize(lambda w: aversion*(w@COV@w)-w@RETURNS,np.ones(5)/5,
        method='SLSQP',bounds=[(0,.55),(0,.55),(0,.65),(0,.8),(.05,.15)],
        constraints=[{'type':'eq','fun':lambda w:w.sum()-1},{'type':'ineq','fun':lambda w:cap-w[0]-w[1]}],options={'ftol':1e-12,'maxiter':300})
    if not result.success: raise RuntimeError('Portfolio optimizer did not converge')
    w=result.x
    emergency=p.expenses*6
    available=max(0,p.savings-emergency)
    sip=min(p.monthly,surplus)
    annual=float(w@RETURNS)
    volatility=float(np.sqrt(w@COV@w))
    return {'risk':label,'risk_score':round(float(np.array(x)[0]@np.array([.18,.18,.25,.14,.25]))*100),
        'surplus':surplus,'sip':sip,'emergency_target':emergency,'emergency_gap':max(0,emergency-p.savings),'investable':available,
        'return':round(annual*100,2),'volatility':round(volatility*100,2),'allocation':[{'name':n,'weight':round(float(a)*100,4),'amount':round(float(a)*available),'monthly':round(float(a)*sip)} for n,a in zip(ASSETS,w)],
        'goal':p.goal,'years':p.years,'warnings':(['Your requested SIP exceeds your monthly surplus; the plan uses the affordable amount.'] if p.monthly>surplus else [])+(['Build your six-month emergency reserve before investing this savings balance.'] if p.savings<emergency else []),
        'method':'Constrained mean-variance optimization (SLSQP), long-only weights, risk-specific equity limit and 5–15% gold.',
        'assumptions':{'annual_returns':dict(zip(ASSETS,(RETURNS*100).tolist())),'data':'Illustrative assumptions, not live market rates. Returns exclude taxes and fees.'}}

def simulate(monthly,lump,years,rate,volatility,goal,inflation=6):
    months=years*12
    rng=np.random.default_rng(73)
    values=np.full(1200,float(lump))
    points=[{'year':0,'invested':lump,'low':lump,'base':lump,'high':lump}]
    sigma=volatility/100
    mu=math.log1p(rate/100)
    for m in range(1,months+1):
        # End-of-month contributions, geometric Brownian monthly steps.
        values=values*np.exp((mu-.5*sigma*sigma)/12+sigma/math.sqrt(12)*rng.standard_normal(1200))+monthly
        if m%12==0:
            lo,mid,hi=np.percentile(values,[10,50,90])
            points.append({'year':m//12,'invested':round(lump+monthly*m),'low':round(float(lo)),'base':round(float(mid)),'high':round(float(hi))})
    base=points[-1]['base']
    return {'points':points,'invested':round(lump+monthly*months),'final':base,'gain':base-round(lump+monthly*months),'real_value':round(base/(1+inflation/100)**years),'goal_probability':round(float(np.mean(values>=goal))*100,1),'goal':goal,'paths':1200,'method':'Seeded Monte Carlo, 10th/50th/90th percentiles; nominal goal, monthly end-period deposits; no taxes/fees.'}

def instruments():
    rows=[('Nifty 50 Index • Demo','Mutual funds',11.0,16,.18,.8,.7,.35,.7),('Flexi-cap Fund • Demo','Mutual funds',12.1,20,.65,.75,.8,.5,.8),('Short Duration Debt • Demo','Mutual funds',6.4,4,.3,.6,.5,.1,.5),('Atlas Technologies • Demo','Stocks',13.8,25,0,.85,.9,.65,.75),('Harbor Bank • Demo','Stocks',11.3,22,0,.7,.7,.45,.7),('Evergreen Consumer • Demo','Stocks',10.1,18,0,.8,.65,.3,.6),('Bank A • 3-year FD','Fixed income',6.7,0,0,.5,.5,.02,.5),('Bank B • 5-year FD','Fixed income',7.0,0,0,.5,.5,.02,.55),('Bank C • Recurring deposit','Fixed income',6.5,0,0,.5,.5,.02,.45)]
    out=[]
    for name,kind,ret,vol,fee,q,m,r,g in rows:
        out.append({'name':name,'type':kind,'return':ret,'volatility':vol,'expense':fee,'score':round(float(RANKER.predict([[q,m,r,g]])[0]),1),'source':'Synthetic demo instrument','features':{'quality':q,'momentum':m,'risk':r,'growth':g}})
    return sorted(out,key=lambda a:-a['score'])

KNOWLEDGE=[
    ('spending transactions statement categorize category anomaly expenses subscriptions','Spending intelligence classifies CSV descriptions with character TF-IDF and logistic regression trained on manually authored synthetic phrases. You can correct categories locally. Isolation Forest and separate heuristics highlight unusual payments, not fraud. Confirm full statement coverage and category treatment before applying monthly income, expenses and EMI averages. This is not a cash-flow forecast.'),
    ('radar forecasting forecast volatility shap model training nav explainable','ML Risk Radar predicts next-30-observation annualized NAV volatility, not returns or crashes. It compares a historical baseline, Random Forest and Gradient Boosting using purged walk-forward validation, separate calibration and untouched test data. SHAP explains tree-model behavior. The Impact tab maps volatility into a hypothetical stress scenario, not a predicted loss.'),
    ('resilience shock job loss medical crash recovery stress','The Resilience Lab tracks monthly bills, cash, investment sales and unpaid obligations under a selected shock. A bounded search compares an affordable extra SIP, an extended deadline and a revised target. These are assumption-based counterfactuals, not guaranteed recovery plans. Run a stress test to see scenario-specific results.'),
    ('allocation portfolio equity weights diversification','Allocation uses constrained mean-variance optimization. Equity exposure is limited by your risk class. Mutual funds and direct equity are correlated; diversification does not eliminate losses.'),
    ('risk conservative balanced growth classifier','The decision tree estimates your risk category from age, surplus, horizon, dependents and tolerance. It was trained on synthetic rule-labelled examples, not investor suitability outcomes.'),
    ('emergency savings reserve expenses','The plan reserves six months of expenses before assigning existing savings to investments. This is a configurable educational planning assumption.'),
    ('sip projection simulation probability goal returns inflation','The simulator generates 1,200 seeded paths using assumed returns and volatility. The shaded range represents 10th to 90th percentiles, not guaranteed outcomes. Inflation reduces purchasing power.'),
    ('ranking stock fund model forest score','The random forest ranks fictional demo instruments using quality, momentum, risk and growth. Its synthetic target is a weighted scoring formula; this is an ML pipeline demonstration, not validated stock prediction.'),
    ('fd deposit rd fixed tax rate','FD and RD values are illustrative. Actual rates, compounding, taxation, eligibility and withdrawal penalties must be checked with the bank.'),
    ('data live real historical backtest','The portfolio explorer uses synthetic instruments. ML Risk Radar separately uses dated real historical NAV snapshots via MFapi.in, with purged temporal model evaluation and SHAP. Neither module has a real-time market feed or a trading backtest. Synthetic classifier/ranker metrics and real-data forecast metrics are reported separately.'),
]

def explain(question,plan):
    import re
    words=set(re.findall(r'\w+',question.lower()))
    ranked=sorted(enumerate(KNOWLEDGE),key=lambda pair:-len(words & set(pair[1][0].split())))
    selected=[(i,k) for i,k in ranked if words & set(k[0].split())][:2]
    if not selected: return {'answer':'Ask about your allocation, risk profile, emergency reserve, SIP projections, investment ranking or data sources. I can explain these calculations using the project knowledge base.','sources':[],'mode':'Local retrieval + deterministic explanation; no LLM connected'}
    context=f"Your current plan is {plan['risk'].lower()}, with an affordable monthly SIP of INR {plan['sip']:,.0f} and an assumed annual return of {plan['return']}%. "
    return {'answer':context+' '.join(k[1] for _,k in selected),'sources':[f'KB-{i+1:02}: '+k[0] for i,k in selected],'mode':'Local keyword retrieval + calculation context; no generative LLM'}
