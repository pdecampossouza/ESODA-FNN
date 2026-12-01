"""Reproducible synthetic educational demos, not the paper's experiments."""
import argparse,csv,json,copy
from pathlib import Path
import numpy as np
from esoda_fnn import ESODAFNN

def make_stream(dataset='rings',n=700,warmup=200,seed=42,drift='gradual'):
    if n<=warmup+20 or warmup<30:raise ValueError('need warm-up and online samples')
    rng=np.random.default_rng(seed);y=rng.choice([-1,1],n);t=np.arange(n)
    if dataset=='rings':
        theta=rng.uniform(-np.pi,np.pi,n);rad=np.where(y==1,1.35,.48)+rng.normal(0,.075,n);X=np.c_[rad*np.cos(theta),rad*np.sin(theta)]
    elif dataset=='corners':
        side=rng.choice([-1,1],n);X=np.c_[side,y*side]*.85+rng.normal(0,.21,(n,2))
    elif dataset=='moons':
        theta=rng.uniform(0,np.pi,n);X=np.where((y==1)[:,None],np.c_[1-np.cos(theta),.5-np.sin(theta)],np.c_[np.cos(theta),np.sin(theta)])+rng.normal(0,.09,(n,2))
    else:raise ValueError('unknown data')
    start=warmup+(n-warmup)//3;end=start+(n-warmup)//4
    p=np.zeros(n) if drift=='static' else (t>=start).astype(float) if drift=='abrupt' else np.clip((t-start)/max(end-start,1),0,1)
    if drift=='static':start=end=n
    if drift=='abrupt':end=start
    # Covariate drift: class relationship moves with rotating/translated geometry.
    angle=.55*p;cs,sn=np.cos(angle),np.sin(angle);X=np.c_[cs*X[:,0]-sn*X[:,1]+.65*p,sn*X[:,0]+cs*X[:,1]-.25*p]
    mu=X[:warmup].mean(0);sd=np.maximum(X[:warmup].std(0),1e-8);X=(X-mu)/sd
    return X,y,start,end

def run(dataset='rings',n=700,warmup=200,seed=42,drift='gradual',gamma=6.,decision_mode='centered',search='random',forgetting=.99,regularize=True,architecture=None):
    X,y,start,end=make_stream(dataset,n,warmup,seed,drift)
    model=ESODAFNN(gamma=gamma,seed=seed,decision_mode=decision_mode,search=search,forgetting=forgetting,regularize=regularize,architecture=architecture).fit(X[:warmup],y[:warmup]);static=copy.deepcopy(model)
    initial=model.snapshot();history=[];snapshots=[initial];changes=[];targets=[];preds=[];static_preds=[];local=None
    for i in range(warmup,n):
        pred=model.predict_one(X[i]);sp=static.predict_one(X[i]);preds.append(pred);static_preds.append(sp);targets.append(int(y[i]));local=model.explain_one(X[i]);model.learn_one(X[i],y[i]);
        change=max(model.changes.values(),default=0.);history.append(dict(t=i+1,prediction=pred,target=int(y[i]),static_prediction=sp,rules=len(model.ids),clouds=len(model.soda.ids),max_rule_change=change,accuracy=float(np.mean(np.array(preds)==targets)),static_accuracy=float(np.mean(np.array(static_preds)==targets)),rolling_accuracy=float(np.mean(np.array(preds[-75:])==targets[-75:]))))
        for k,v in model.changes.items():changes.append(dict(t=i+1,rule_id=k,degree=v))
        if (i+1-warmup)%20==0 or i==n-1:snapshots.append(model.snapshot())
    return dict(model=model,static=static,X=X,y=y,history=history,snapshots=snapshots,changes=changes,local=local,start=start,end=end,warmup=warmup,dataset=dataset,drift=drift,seed=seed,summary=dict(dataset=dataset,seed=seed,drift=drift,gamma=gamma,decision_mode=decision_mode,search=search,forgetting=forgetting,selected_neuron=model.neuron,selected_activation=model.activation,sampled_ties=len(model.tied_sampled),unique_sampled=len(set((r['neuron'],r['activation']) for r in model.draws)),search_accuracy=model.search_accuracy,pruned_training_accuracy=model.training_accuracy,initial_clouds=len(model.initial_ids),initial_rules=len(initial['rules']),final_rules=len(model.ids),online_accuracy=history[-1]['accuracy'],static_accuracy=history[-1]['static_accuracy'],final_rolling_accuracy=history[-1]['rolling_accuracy'],covariance_cap_events=model.rls.cap_events))

def csv_save(path,rows):
    if rows:
        with open(path,'w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def save(result,out):
    from plots import generate
    out=Path(out);out.mkdir(parents=True,exist_ok=True);m=result['model']
    (out/'summary.json').write_text(json.dumps(result['summary'],indent=2));csv_save(out/'history.csv',result['history']);csv_save(out/'architecture_grid.csv',m.search_results);csv_save(out/'stochastic_trials.csv',m.draws);csv_save(out/'bolasso.csv',m.bolasso_report);csv_save(out/'rule_changes.csv',result['changes']);csv_save(out/'events.csv',[dict(t=t,event=k,rule_id=i) for t,k,i in m.events]);(out/'final_rules.txt').write_text(m.show_rules(),encoding='utf-8')
    csv_save(out/'rule_snapshots.csv',[dict(t=s['t'],rule_id=rr['id'],coefficient=rr['coefficient'],support=rr['support'],g=rr['g'],**{f'center_{i+1}':v for i,v in enumerate(rr['center'])},**{f'sigma_{i+1}':v for i,v in enumerate(rr['sigma'])},**{f'weight_{i+1}':v for i,v in enumerate(rr['weights'])}) for s in result['snapshots'] for rr in s['rules']])
    e=result['local'];csv_save(out/'local_contributions.csv',[dict(rule_id='bias',activation=1.,coefficient=e['bias'],contribution=e['bias'])]+[dict(rule_id=i,activation=float(z),coefficient=float(v),contribution=float(c)) for i,z,v,c in zip(e['ids'],e['activations'],e['coefficients'],e['contributions'])]);generate(result,out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['rings','corners','moons'],default='rings');p.add_argument('--drift',choices=['static','abrupt','gradual'],default='gradual');p.add_argument('--n',type=int,default=700);p.add_argument('--warmup',type=int,default=200);p.add_argument('--seed',type=int,default=42);p.add_argument('--gamma',type=float,default=6.);p.add_argument('--forgetting',type=float,default=.99);p.add_argument('--decision',choices=['centered','sign'],default='centered');p.add_argument('--search',choices=['random','exhaustive'],default='random');p.add_argument('--no-bolasso',action='store_true');p.add_argument('--out',default='results');a=p.parse_args();r=run(a.dataset,a.n,a.warmup,a.seed,a.drift,a.gamma,a.decision,a.search,a.forgetting,not a.no_bolasso);save(r,a.out);print(json.dumps(r['summary'],indent=2))
