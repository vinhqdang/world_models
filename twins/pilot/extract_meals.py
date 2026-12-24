import glob,sys,numpy as np,pandas as pd
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/CGMacros-[0-9]*.csv')):
    d=pd.read_csv(f); d.columns=[c.strip() for c in d.columns]; pid=int(f[-7:-4])
    d['Timestamp']=pd.to_datetime(d['Timestamp']); d=d.set_index('Timestamp').sort_index()
    m=d[d['Meal Type'].notna()]
    for t,r in m.iterrows():
        for s in ('Libre GL','Dexcom GL'):
            g=d[s].loc[t:t+pd.Timedelta(minutes=120)].dropna()
            if len(g)<100: continue
            b=d[s].loc[t-pd.Timedelta(minutes=15):t].mean()
            x=(g-b).clip(lower=0); rows.append(dict(pid=pid,t=t,sensor=s[:5],meal=str(r['Meal Type']).lower().strip(),c=r['Carbs'],p=r['Protein'],f=r['Fat'],fi=r['Fiber'],iauc=x.mean()*120/60,rise=(g-b).max(),auc=g.mean()))
D=pd.DataFrame(rows); D.to_csv(sys.argv[2],index=False)
B=D[(D.meal=='breakfast')&(D.sensor=='Libre')].copy(); B['key']=B[['c','p','f','fi']].round(0).astype(str).agg('/'.join,axis=1)
print('people',D.pid.nunique(),'breakfasts',len(B)); vc=B.key.value_counts(); print(vc.head(14))
r=B.groupby(['pid','key']).size(); print('person-meal cells',len(r),'cells n>=2',(r>=2).sum(),'people with >=1 repeated',r[r>=2].reset_index().pid.nunique(),'people with >=2 repeated',(r[r>=2].reset_index().groupby('pid').size()>=2).sum()); print(r.value_counts())
