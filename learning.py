"""Offline Bolasso and online RLS; ESODA-FNN, Eqs.51--55."""
import warnings
import numpy as np
from sklearn.linear_model import LassoLars
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning

def _lasso(Z,y,alpha):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        model=LassoLars(alpha=alpha,fit_intercept=True).fit(Z,y)
    return model.coef_, model.predict

def bolasso(Z,y,bt=16,consensus=.6,seed=42,alpha=None):
    Z=np.asarray(Z);y=np.asarray(y);rng=np.random.default_rng(seed)
    if alpha is None:
        scale=max(np.max(np.abs((Z-Z.mean(0)).T@(y-y.mean())))/len(y),1e-6)
        grid=scale*np.array([.005,.02,.08,.2,.5])
        splits=list(KFold(n_splits=3,shuffle=True,random_state=seed).split(Z))
        loss=[]
        for a in grid:
            loss.append(np.mean([np.mean((_lasso(Z[tr],y[tr],a)[1](Z[te])-y[te])**2) for tr,te in splits]))
        alpha=float(grid[np.argmin(loss)])
    hits=np.zeros(Z.shape[1],int)
    for _ in range(bt):
        ix=rng.integers(len(y),size=len(y)); coef,_=_lasso(Z[ix],y[ix],alpha)
        hits+=np.abs(coef)>1e-9
    freq=hits/bt; selected=freq>=consensus
    fallback=not np.any(selected)
    if fallback: selected[np.argmax(freq+1e-10*np.var(Z,axis=0))]=True
    return selected,freq,float(alpha),fallback

class RLS:
    def __init__(self,psi=.99,omega=1000.,cov_cap=1e7):
        if not 0<psi<=1 or omega<=0 or cov_cap<omega: raise ValueError('invalid RLS settings')
        self.psi,self.omega,self.cov_cap=psi,omega,cov_cap;self.cap_events=0
    def fit(self,Z,y,ids):
        self.ids=list(ids);self.v=np.linalg.pinv(Z,rcond=1e-8)@y;self.Q=np.eye(len(self.v))*self.omega;return self
    def resize(self,ids):
        if list(ids)==self.ids:return
        old=[0]+self.ids;new=[0]+list(ids);pairs=[(i,old.index(k)) for i,k in enumerate(new) if k in old];ii,jj=map(list,zip(*pairs))
        v=np.zeros(len(new));Q=np.eye(len(new))*self.omega;v[ii]=self.v[jj];Q[np.ix_(ii,ii)]=self.Q[np.ix_(jj,jj)]
        self.ids=list(ids);self.v=v;self.Q=Q
    def update(self,z,y):
        qz=self.Q@z;gain=qz/(self.psi+z@qz);self.v+=gain*(y-z@self.v)
        Q=(self.Q-np.outer(gain,qz))/self.psi;Q=(Q+Q.T)/2
        # Explicit numerical safety for the paper's very aggressive psi=.09.
        eig,U=np.linalg.eigh(Q)
        if eig.min()<1e-10 or eig.max()>self.cov_cap:
            self.cap_events+=1;Q=(U*np.clip(eig,1e-10,self.cov_cap))@U.T
        self.Q=Q
