import unittest
import numpy as np
from operators import fuzzy_neuron,uninorm,nullnorm
from activations import ACTIVATIONS,activate,decision
from soda import SODA,distances
from learning import RLS,bolasso
from interpretability import rule_change
from demo import make_stream,run
from esoda_fnn import ESODAFNN

class Tests(unittest.TestCase):
    def test_and_or(self):
        a=np.array([.2,.7]);w=np.array([.3,.5]);self.assertAlmostEqual(fuzzy_neuron(a,w,.4,'AND'),np.prod(a+w-a*w));self.assertAlmostEqual(fuzzy_neuron(a,w,.4,'OR'),1-np.prod(1-a*w))
    def test_neutral(self):
        x=np.linspace(0,1,11)
        for g in [.0,.25,.5,.75,1.]:np.testing.assert_allclose(uninorm(x,g,g),x,atol=1e-12)
    def test_annihilator(self):
        for g in [.0,.25,.5,.75,1.]:np.testing.assert_allclose(nullnorm(np.linspace(0,1,11),g,g),g,atol=1e-12)
    def test_null_not_constant(self):
        self.assertNotEqual(float(fuzzy_neuron([.1,.2],[1,1],.5,'NULL')),float(fuzzy_neuron([.8,.9],[1,1],.5,'NULL')))
    def test_output_thresholds(self):
        Z=np.array([[1.,-2],[1,2]]);v=np.array([0.,1.]);
        for a in ACTIVATIONS:np.testing.assert_array_equal(decision(Z,v,a),[-1,1])
        np.testing.assert_array_equal(decision(Z,v,'sigmoid','sign'),[1,1]);np.testing.assert_array_equal(decision(Z,v,'raf','sign'),[1,1]);np.testing.assert_array_equal(decision(Z,v,'relu','sign'),[0,1])
    def test_soda_moments(self):
        X=np.array([[0.,0.],[1,0],[0,1],[-1,0],[2.,2.]]);s=SODA().fit(X[:4]);s.update(X[4]);np.testing.assert_allclose(s.mean,X.mean(0));np.testing.assert_allclose(s.m2,((X-X.mean(0))**2).sum(0));self.assertEqual(sum(p.n for p in s.planes),len(X));self.assertEqual(sum(s.support),len(X))
    def test_soda_angular(self):
        X=np.array([[0.,0.],[1,0],[0,1],[-1,0],[2.,2.]]);s=SODA().fit(X[:4]);s.update(X[4]);M,A=distances(X,X,np.ones(2));np.testing.assert_allclose(s.radii,[np.sqrt((M*M).mean())/s.gamma,np.sqrt((A*A).mean())/s.gamma],atol=1e-9)
    def test_rls_exact_fixed_basis(self):
        rng=np.random.default_rng(42);Z=rng.normal(size=(30,4));y=rng.normal(size=30);r=RLS(psi=1);r.fit(Z[:5],y[:5],[1,2,3]);v0=r.v.copy();P0=r.Q.copy()
        for x,t in zip(Z[5:],y[5:]):r.update(x,t)
        want=np.linalg.solve(np.linalg.inv(P0)+Z[5:].T@Z[5:],np.linalg.inv(P0)@v0+Z[5:].T@y[5:]);np.testing.assert_allclose(r.v,want,atol=1e-7)
    def test_resize(self):
        r=RLS().fit(np.array([[1,0,1],[1,1,0],[1,.5,.5]]),np.array([-1,1,1]),[5,7]);old=r.v.copy();r.resize([7,9]);np.testing.assert_allclose(r.v,[old[0],old[2],0]);self.assertTrue(np.all(np.linalg.eigvalsh(r.Q)>0))
    def test_bolasso(self):
        rng=np.random.default_rng(3);Z=rng.normal(size=(100,4));y=Z[:,0]+.01*rng.normal(size=100);mask,f,_,_=bolasso(Z,y,bt=8,alpha=.1);self.assertTrue(mask[0]);self.assertFalse(mask[1:].any())
    def test_rule_change(self):
        self.assertAlmostEqual(rule_change([0],[1],[0],[2]),0);self.assertGreater(rule_change([0],[1],[3],[1]),.5)
    def test_model_and_explanation(self):
        X,y,_,_=make_stream(n=130,warmup=70);m=ESODAFNN().fit(X[:70],y[:70]);e=m.explain_one(X[70]);self.assertAlmostEqual(e['latent_score'],e['bias']+sum(e['contributions']));self.assertEqual(len(m.search_results),24);self.assertEqual(len(m.draws),20);self.assertEqual(m.search_accuracy,max(x['accuracy'] for x in m.draws));a=m.architecture
        for x,k in zip(X[70:],y[70:]):m.learn_one(x,k)
        self.assertEqual(a,m.architecture);self.assertTrue(np.isfinite(m.rls.v).all());self.assertEqual(len(m.rls.v),len(m.ids)+1)
    def test_reproducibility(self):
        X,y,_,_=make_stream(n=100,warmup=70);a=ESODAFNN().fit(X[:70],y[:70]);b=ESODAFNN().fit(X[:70],y[:70]);self.assertEqual(a.architecture,b.architecture);np.testing.assert_allclose(a.rls.v,b.rls.v)
    def test_no_future_labels(self):
        X,y,_,_=make_stream(n=100,warmup=70);a=ESODAFNN().fit(X[:70],y[:70]);p=a.predict_one(X[70]);b=a.explain_one(X[70]);self.assertEqual(p,b['prediction']);self.assertEqual(a.t,70)

if __name__=='__main__':unittest.main()
