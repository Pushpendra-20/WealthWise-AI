"""Monthly cash-flow stress testing and bounded counterfactual search.

No forecasts or live data: this engine tests user-selected shocks under the
portfolio's illustrative return assumptions. Same random paths pair comparisons.
"""
import numpy as np
from engine import profile_plan


def trajectory(p, s, plan, months=None, extra=0, stochastic=False):
    months = months or p.years * 12
    count = 600 if stochastic else 1
    cash = np.full(count, min(p.savings, plan['emergency_target']), dtype=float)
    assets = np.full(count, float(plan['investable']))
    arrears = np.zeros(count)
    first_shortfall = None
    first_reserve_empty = None
    total_unpaid = 0.0
    liquidations = 0.0
    contributions = 0.0
    rows = []
    rng = np.random.default_rng(2026)
    equity = sum(a['weight'] for a in plan['allocation'][:2]) / 100
    end = s.start_month + s.duration - 1
    recovery_start = max(end, s.start_month) + 1
    rate = np.log1p(plan['return'] / 100) / 12
    sigma = plan['volatility'] / 100
    points = [{'month': 0, 'funds': round(plan['investable']), 'cash': round(float(cash[0])), 'unpaid': 0}]
    for month in range(1, months + 1):
        if stochastic:
            growth = np.exp(rate - sigma*sigma/24 + sigma/np.sqrt(12)*rng.standard_normal(count))
        else:
            growth = np.exp(rate)
        assets *= growth
        if month == s.start_month:
            assets *= 1 - equity*s.market_drop/100
        active = s.start_month <= month <= end
        income = p.income * (1 - s.income_loss/100) if active else p.income
        bills = p.expenses * (1 + s.expense_increase/100 if active else 1) + p.emi
        if month == s.start_month:
            bills += s.medical_cost
        available = income - bills
        # Each month: essentials -> arrears -> reserve -> SIP -> spare cash.
        deposit = np.full(count, max(available, 0.0), dtype=float)
        paid = np.minimum(deposit, arrears)
        arrears -= paid
        deposit -= paid
        reserve_topup = np.minimum(deposit, np.maximum(0, plan['emergency_target'] - cash))
        cash += reserve_topup
        deposit -= reserve_topup
        requested = plan['sip'] + (extra if month >= recovery_start else 0)
        sip = np.minimum(deposit, requested)
        assets += sip
        cash += deposit - sip
        need = np.full(count, max(-available, 0.0), dtype=float)
        from_cash = np.minimum(cash, need)
        cash -= from_cash
        need -= from_cash
        # Accessible fraction and haircut explicitly approximate liquidity limits.
        sale = np.minimum(assets * s.liquid_access/100, need / (1 - s.sale_haircut/100))
        proceeds = sale * (1 - s.sale_haircut/100)
        assets -= sale
        need -= proceeds
        arrears += need
        goal_funds = np.maximum(0, assets + np.maximum(0, cash-plan['emergency_target']) - arrears)
        if not stochastic:
            if first_shortfall is None and need[0] > .01: first_shortfall = month
            if first_reserve_empty is None and cash[0] < .01: first_reserve_empty = month
            total_unpaid += float(need[0])
            liquidations += float(sale[0])
            contributions += float(sip[0])
            rows.append({'month':month,'income':round(income,2),'bills':round(bills,2),'sip':round(float(sip[0]),2),'cash':round(float(cash[0]),2),'portfolio':round(float(assets[0]),2),'unpaid':round(float(arrears[0]),2),'new_shortfall':round(float(need[0]),2),'sold':round(float(sale[0]),2),'funds':round(float(goal_funds[0]),2)})
        if month % 12 == 0 or month <= min(24, months):
            points.append({'month':month,'funds':round(float(np.median(goal_funds))),'cash':round(float(np.median(cash))),'unpaid':round(float(np.median(arrears)))})
    return {'funds':round(float(np.median(goal_funds)),2),'cash':round(float(np.median(cash)),2),'unpaid':round(float(np.median(arrears)),2),'first_shortfall':first_shortfall,'reserve_empty':first_reserve_empty,'total_unpaid':round(total_unpaid,2),'liquidations':round(liquidations,2),'contributions':round(contributions,2),'points':points,'ledger':rows,'probability':round(float(np.mean((goal_funds >= p.goal) & (arrears < .01)))*100,1) if stochastic else None}


def resilience_report(p, s):
    plan = profile_plan(p)
    neutral = s.model_copy(update={'income_loss':0,'expense_increase':0,'medical_cost':0,'market_drop':0})
    baseline = trajectory(p, neutral, plan)
    stress = trajectory(p, s, plan)
    random_base = trajectory(p, neutral, plan, stochastic=True)
    random_stress = trajectory(p, s, plan, stochastic=True)
    capacity = max(0, p.income-p.expenses-p.emi-plan['sip'])
    maximum = trajectory(p, s, plan, extra=capacity)
    feasible = maximum['funds'] >= p.goal and maximum['unpaid'] < .01
    low, high = 0.0, capacity
    if feasible:
        for _ in range(22):
            mid = (low+high)/2
            trial = trajectory(p,s,plan,extra=mid)
            if trial['funds'] >= p.goal and trial['unpaid'] < .01: high = mid
            else: low = mid
    extra = (0 if stress['funds'] >= p.goal and stress['unpaid'] < .01 else min(capacity, np.ceil(high))) if feasible else capacity
    recovered = trajectory(p,s,plan,extra=extra)
    recovered_mc = trajectory(p,s,plan,extra=extra,stochastic=True)
    # Find earliest month meeting original target with unchanged SIP, up to +10y.
    extended = trajectory(p,s,plan,months=p.years*12+120)
    earliest = next((r['month'] for r in extended['ledger'] if r['month'] >= p.years*12 and r['funds'] >= p.goal and r['unpaid'] < .01),None)
    chart = []
    for b,t,r in zip(baseline['points'],stress['points'],recovered['points']):
        chart.append({'month':b['month'],'baseline':b['funds'],'stress':t['funds'],'recovery':r['funds']})
    shock_end = s.start_month+s.duration-1
    end_row = stress['ledger'][min(shock_end,len(stress['ledger']))-1]
    return {
        'scenario':s.model_dump(),'profile_name':p.name,'goal':p.goal,'goal_name':p.goal_name,'years':p.years,
        'baseline':baseline,'stress':stress,'chart':chart,
        'probabilities':{'baseline':random_base['probability'],'stress':random_stress['probability'],'recovery':recovered_mc['probability'],'paths':600},
        'impact':{'wealth_gap':round(baseline['funds']-stress['funds']), 'goal_gap':round(max(0,p.goal-stress['funds'])),'cash_after_shock':end_row['cash'],'unpaid_after_shock':end_row['unpaid'],'first_shortfall':stress['first_shortfall'],'reserve_empty':stress['reserve_empty']},
        'recovery':{'extra_sip':float(extra),'capacity':capacity,'feasible':bool(feasible),'funds':recovered['funds'],'unpaid':recovered['unpaid'],'remaining_gap':round(max(0,p.goal-recovered['funds'])),'start_month':shock_end+1,'delay_months':earliest-p.years*12 if earliest is not None else None,'revised_target':stress['funds'],'target_feasible':stress['unpaid']<.01},
        'evidence':[
            {'title':'Cash-flow priority','detail':'Essentials and EMIs first, then unpaid bills, reserve replenishment, SIP, and remaining surplus into cash. Arrears have no modeled interest.'},
            {'title':'Liquidity boundary','detail':f"Each month at most {s.liquid_access}% of remaining investments can be sold, with a {s.sale_haircut}% haircut. Unsatisfied bills remain explicit arrears; no borrowing is invented."},
            {'title':'Market shock','detail':f"One {s.market_drop}% drop applies only to the {sum(a['weight'] for a in plan['allocation'][:2]):.1f}% equity share at the start of month {s.start_month}; portfolio-wide return assumption is {plan['return']}% annually."},
            {'title':'Goal accounting','detail':'Goal funds = portfolio + cash above the original six-month reserve − unpaid bills, floored at zero. Unlike the SIP-only simulator, this lab also saves unused monthly surplus as cash. No salary growth, cash interest, taxes or fees beyond the selected haircut.'},
            {'title':'Recovery search','detail':'Bounded binary search finds the smallest extra SIP (rounded up to a rupee) meeting the nominal target under deterministic return assumptions. It starts after the shock; total SIP cannot exceed normal monthly surplus. This moves existing spare cash into investments, not new income.'},
            {'title':'Uncertainty','detail':'600 paired seeded Monte Carlo paths estimate conditional goal probabilities. Recovery search uses deterministic assumptions, so a feasible recovery is not a guaranteed outcome. Same random draws compare baseline, stress and recovery.'}
        ]}
