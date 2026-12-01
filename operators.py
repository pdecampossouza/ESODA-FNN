"""Four logical neurons, ESODA-FNN (2021), Eqs. 1--9.
Product and probabilistic sum; interior cross-region conventions documented.
"""
import numpy as np
NEURONS=('AND','OR','UNI','NULL')

def uninorm(x,y,g):
    g=np.asarray(g,float); lo=np.maximum(g,1e-12); hi=np.maximum(1-g,1e-12)
    # Historical min/max cross-region convention; enforce identity on boundary.
    v=np.where((x<=g)&(y<=g),x*y/lo,np.where((x>=g)&(y>=g),g+(1-g)*(1-(1-(x-g)/hi)*(1-(y-g)/hi)),np.where(g>.5,np.minimum(x,y),np.maximum(x,y))))
    return np.clip(np.where(g==0,x+y-x*y,np.where(g==1,x*y,v)),0,1)

def nullnorm(x,y,g):
    g=np.asarray(g,float);lo=np.maximum(g,1e-12);hi=np.maximum(1-g,1e-12)
    # Correct scaled product above g; mixed region equals annihilator.
    v=np.where((x<=g)&(y<=g),g*(1-(1-x/lo)*(1-y/lo)),np.where((x>=g)&(y>=g),g+(x-g)*(y-g)/hi,g))
    return np.clip(np.where(g==0,x*y,np.where(g==1,x+y-x*y,v)),0,1)

def fuzzy_neuron(a,w,g,kind):
    a,w=np.asarray(a,float),np.asarray(w,float)
    if kind=='AND': return np.prod(a+w-a*w,axis=-1)
    if kind=='OR': return 1-np.prod(1-a*w,axis=-1)
    if kind not in ('UNI','NULL'): raise ValueError('unknown neuron')
    b=a*w+(1-w)*np.asarray(g)[...,None]
    result=b[...,0]
    fn=uninorm if kind=='UNI' else nullnorm
    # Do NOT initialize a nullnorm fold at its annihilator (constant output).
    for i in range(1,b.shape[-1]): result=fn(result,b[...,i],g)
    return result
