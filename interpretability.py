"""Gaussian intersection similarity (Eqs.47--50), not Bhattacharyya distance."""
import numpy as np

def gaussian_overlap(c1,s1,c2,s2):
    # The crossing between centers has highest common membership. Equal centers
    # intersect at their common peak. Avoid ill-conditioned quadratic roots.
    return np.exp(-.5*((np.asarray(c1)-c2)/(np.asarray(s1)+s2))**2)

def rule_change(c1,s1,c2,s2):
    return float(1-np.min(gaussian_overlap(c1,s1,c2,s2)))

