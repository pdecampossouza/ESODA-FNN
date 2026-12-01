"""ESODA-FNN, educational equation-guided Python reconstruction (2021)."""
from itertools import product
import numpy as np
from soda import SODA
from operators import NEURONS,fuzzy_neuron
from activations import ACTIVATIONS,activate,decision
from learning import RLS,bolasso
from interpretability import rule_change

class ESODAFNN:
    def __init__(self,gamma=6.,n_trials=20,bootstrap=16,consensus=.6,seed=42,forgetting=.99,decision_mode='centered',search='random',sigma_floor=.08,regularize=True,architecture=None):
        if n_trials<1 or bootstrap<1 or not 0<consensus<=1 or seed<0:raise ValueError('invalid search/regularization settings')
        if decision_mode not in ('centered','sign') or search not in ('random','exhaustive'):raise ValueError('invalid search or decision mode')
        if architecture is not None and (len(architecture)!=2 or architecture[0] not in NEURONS or architecture[1] not in ACTIVATIONS):raise ValueError('invalid fixed architecture')
        self.soda=SODA(gamma,sigma_floor);self.rls=RLS(forgetting);self.n_trials=n_trials;self.bootstrap=bootstrap;self.consensus=consensus;self.seed=seed;self.decision_mode=decision_mode;self.search=search;self.regularize=regularize;self.fixed_architecture=architecture
    def _params(self,ids):
        # Same seeded rule parameters across candidates and persistent IDs.
        values=np.array([np.random.default_rng(np.random.SeedSequence([self.seed,int(i)])).uniform(0,1,self.d+1) for i in ids])
        return values[:,:self.d],values[:,-1]
    def _positions(self,ids):
        return [self.soda.ids.index(i) for i in ids]
    def _z(self,X,ids,kind):
        X=np.atleast_2d(np.asarray(X,float));pos=self._positions(ids);w,g=self._params(ids)
        a=np.exp(-.5*((X[:,None,:]-self.soda.centers[pos])/self.soda.sigmas[pos])**2)
        return np.column_stack((np.ones(len(X)),fuzzy_neuron(a,w,g,kind)))
    def fit(self,X,y):
        X,y=np.asarray(X,float),np.asarray(y)
        if X.ndim!=2 or len(X)!=len(y) or len(X)<6 or X.shape[1]<1 or not np.isfinite(X).all():raise ValueError('invalid warm-up')
        if set(np.unique(y))!={-1,1}:raise ValueError('binary labels must be -1,+1 and both present in warm-up')
        self.d=X.shape[1];self.t=len(X);self.soda.fit(X);ids=list(self.soda.ids);self.events=[];self.changes={}
        rng=np.random.default_rng(self.seed);pairs=list(product(NEURONS,ACTIVATIONS));draws=[pairs[i] for i in rng.integers(len(pairs),size=self.n_trials)] if self.search=='random' else pairs.copy()
        if self.fixed_architecture is not None:draws=[tuple(self.fixed_architecture)]
        # Full-grid diagnostics are not eligible unless sampled. No stream labels used.
        self.search_results=[];cache={}
        for k in NEURONS:
            Z=self._z(X,ids,k);v=np.linalg.pinv(Z,rcond=1e-8)@y;cache[k]=(Z,v)
            for f in ACTIVATIONS:
                pred=decision(Z,v,f,self.decision_mode);self.search_results.append(dict(neuron=k,activation=f,accuracy=float(np.mean(pred==y)),zero_predictions=int(np.sum(pred==0)),draws=draws.count((k,f))))
        lookup={(r['neuron'],r['activation']):r['accuracy'] for r in self.search_results}
        self.architecture=max(draws,key=lambda p:lookup[p]);self.neuron,self.activation=self.architecture
        self.draws=[{'trial':j+1,'neuron':k,'activation':f,'accuracy':lookup[k,f]} for j,(k,f) in enumerate(draws)]
        self.search_accuracy=lookup[self.architecture];self.tied_sampled=list(dict.fromkeys(p for p in draws if np.isclose(lookup[p],self.search_accuracy,atol=1e-12,rtol=0)))
        Z,_=cache[self.neuron]
        if self.regularize:mask,freq,alpha,fallback=bolasso(Z[:,1:],y,self.bootstrap,self.consensus,self.seed)
        else:mask=np.ones(len(ids),bool);freq=np.ones(len(ids));alpha=None;fallback=False
        self.initial_ids=ids;self.pruned=set(i for i,keep in zip(ids,mask) if not keep);self.bolasso_report=[dict(rule_id=i,frequency=float(f),selected=bool(k)) for i,f,k in zip(ids,freq,mask)];self.lasso_alpha=alpha;self.bolasso_fallback=fallback
        self.ids=[i for i in ids if i not in self.pruned];self.rls.fit(self._z(X,self.ids,self.neuron),y,self.ids)
        self.training_accuracy=float(np.mean(self.predict(X)==y));return self
    def predict(self,X):return decision(self._z(X,self.ids,self.neuron),self.rls.v,self.activation,self.decision_mode)
    def predict_one(self,x):return int(self.predict(x)[0])
    def explain_one(self,x):
        z=self._z(x,self.ids,self.neuron)[0];contributions=z[1:]*self.rls.v[1:]
        return {'ids':list(self.ids),'activations':z[1:].copy(),'coefficients':self.rls.v[1:].copy(),'contributions':contributions,'bias':float(self.rls.v[0]),'latent_score':float(z@self.rls.v),'activated_output':float(activate(z,self.rls.v,self.activation)[0]),'prediction':self.predict_one(x),'activation':self.activation,'decision_mode':self.decision_mode}
    def snapshot(self):
        pos=self._positions(self.ids);w,g=self._params(self.ids)
        return {'t':self.t,'neuron':self.neuron,'activation':self.activation,'rules':[dict(id=i,center=self.soda.centers[p].copy(),sigma=self.soda.sigmas[p].copy(),support=int(self.soda.support[p]),weights=ww.copy(),g=float(gg),coefficient=float(v)) for i,p,ww,gg,v in zip(self.ids,pos,w,g,self.rls.v[1:])]}
    def show_rules(self,names=None,min_weight=None):
        names=names or [f'x{i+1}' for i in range(self.d)];out=[]
        for r in self.snapshot()['rules']:
            # AND first-level weight is an OR offset: effective influence 1-w.
            impact=1-r['weights'] if self.neuron=='AND' else r['weights']
            terms=[f'{name} is Gaussian(c={c:.3f}, sigma={s:.3f}) [w={w:.3f}, influence={imp:.3f}]' for name,c,s,w,imp in zip(names,r['center'],r['sigma'],r['weights'],impact) if min_weight is None or imp>=min_weight]
            link=' '+self.neuron+' ' if self.neuron in ('AND','OR') else f" {self.neuron}(g={r['g']:.3f}) "
            out.append(f"R{r['id']:03d}: IF "+(link.join(terms) or '[all terms hidden]')+f" THEN signed coefficient={r['coefficient']:+.5f}; support={r['support']}")
        return '\n'.join(out)
    def learn_one(self,x,y):
        x=np.asarray(x,float)
        if x.shape!=(self.d,) or not np.isfinite(x).all() or y not in (-1,1):raise ValueError('invalid observation')
        old={r['id']:r for r in self.snapshot()['rules']};self.t+=1;self.soda.update(x)
        self.ids=[i for i in self.soda.ids if i not in self.pruned]
        if not self.ids:
            i=self.soda.ids[int(np.argmax(self.soda.support))];self.pruned.discard(i);self.ids=[i];self.events.append((self.t,'fallback_reactivate',i))
        for i in sorted(set(self.ids)-old.keys()):self.events.append((self.t,'rule_birth',i))
        for i in sorted(old.keys()-set(self.ids)):self.events.append((self.t,'rule_retire',i))
        self.rls.resize(self.ids);self.rls.update(self._z(x,self.ids,self.neuron)[0],y)
        self.changes={r['id']:rule_change(old[r['id']]['center'],old[r['id']]['sigma'],r['center'],r['sigma']) for r in self.snapshot()['rules'] if r['id'] in old}
        return self
