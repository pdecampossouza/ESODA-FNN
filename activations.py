"""Single output activation following the historical MATLAB x*w topology.
The sign mode exposes the positive-output degeneracy of Eqs. 11--13.
"""
import numpy as np
ACTIVATIONS=('linear','sigmoid','raf','relu','leakyrelu','elu')

def activate(Z,v,kind,alpha=.01,raf_b=1.):
    Z=np.atleast_2d(Z);v=np.asarray(v);s=Z@v
    if kind=='linear': return s
    if kind=='sigmoid': return 1/(1+np.exp(-np.clip(s,-700,700)))
    if kind=='relu': return np.maximum(s,0)
    if kind=='leakyrelu': return np.maximum(alpha*s,s)
    if kind=='elu': return np.where(s>0,s,alpha*np.expm1(np.minimum(s,0)))
    if kind=='raf':
        den=np.linalg.norm(Z,axis=1)*np.linalg.norm(v)
        cos=np.divide(s,den,out=np.zeros_like(s),where=den>1e-12)
        return np.exp(-raf_b*(1-np.clip(cos,-1,1)))
    raise ValueError('unknown activation')

def decision(Z,v,kind,mode='centered',alpha=.01,raf_b=1.):
    value=activate(Z,v,kind,alpha,raf_b)
    if mode=='centered':
        # Mathematically equivalent to a signed latent-score decision for
        # monotone heads; compare s directly to avoid saturation roundoff.
        return np.where(np.atleast_2d(Z)@v>0,1,-1)
    if mode=='sign': return np.sign(value).astype(int) # zero = abstention
    raise ValueError('unknown decision mode')
