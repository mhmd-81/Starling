import unittest
import tempfile
import numpy as np
from starling.adaptive_strategy import run_extended_stream, STRATEGIES
from starling.model_factory import METHODS
from starling.model_storage import save_state, load_state
from starling.model_bank import ModelBank

class ExtendedTests(unittest.TestCase):
    def test_all_combinations_and_roundtrip(self):
        rng=np.random.default_rng(42)
        train=rng.normal(size=400); test=rng.normal(size=180)
        for method in METHODS:
            for strategy in STRATEGIES:
                with self.subTest(method=method,strategy=strategy):
                    out=run_extended_stream(train,test,'X',method,strategy,W=100,K=50,window=12,lag=4,
                                            forest_window=12,mlp_max_iter=5,delta=.1)
                    self.assertEqual(len(out['scores']),len(test))
                    self.assertTrue(np.isfinite(out['scores']).any())
                    with tempfile.TemporaryDirectory() as d:
                        state=out['final_state']; path=save_state(state,d+'/state.joblib')
                        np.testing.assert_allclose(state.score(test),load_state(path).score(test),equal_nan=True)
    def test_recurring_regime(self):
        rng=np.random.default_rng(2); a=rng.normal(size=600); b=rng.normal(10,1,300)
        out=run_extended_stream(a,np.r_[b,a[:300]],'X','rolling_median','drift_bank',W=100,K=100,
                                window=10,delta=.3,bank_limit=.3,bank_flag_frac=1,persistence=1)
        self.assertGreater(len(out['reuses']),0)
    def test_mask_no_future(self):
        rng=np.random.default_rng(1); train=rng.normal(size=400); test=rng.normal(size=150)
        kw=dict(W=100,K=20,lag=4,mask_size=4,mlp_max_iter=5)
        a=run_extended_stream(train,test,'X','masked_mlp','static',**kw)
        b=run_extended_stream(train,test[:100],'X','masked_mlp','static',**kw)
        np.testing.assert_allclose(a['scores'][:100-a['delay']],b['scores'][:100-a['delay']],equal_nan=True)
        self.assertTrue(np.isnan(b['scores'][-b['delay']:]).all())
