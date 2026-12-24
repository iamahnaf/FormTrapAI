"""Run from the repository root with python Code/test_experiment.py."""
import unittest
import ssl_models as s
import evaluation
from ssl_models import np, pd, OUT, ROOT, json, joblib
from sklearn.metrics import f1_score


class ExperimentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = s.read_data()
        cls.y = s.labels(cls.df)
        cls.groups = s.group_ids(cls.df)
        cls.dev, cls.test, cls.folds = s.split_data(cls.y,cls.groups)

    def test_partition(self):
        self.assertEqual(len(self.dev)+len(self.test),int((self.y>=0).sum()))
        for a,b in self.folds:
            train = self.dev[a]
            pool = s.pool_for(self.y,self.groups,train)
            seen = self.groups[np.r_[train,pool]]
            withheld = self.groups[np.r_[self.dev[b],self.test]]
            self.assertFalse(np.intersect1d(seen,withheld).size)
            self.assertTrue((self.y[pool]==-1).all())

    def test_missing_and_threshold_rules(self):
        sample = pd.DataFrame({'URL-honeypot':['  ']*1907+[None,'filled']})
        np.testing.assert_array_equal(s.labels(sample)[-4:], [0,-1,-1,1])
        empty = pd.DataFrame({'Email':[None],'Phone Number':[None],'Message':[None]})
        self.assertEqual(s.numeric_features(empty).sum().sum(),0)

    def test_results(self):
        cv = pd.read_csv(OUT/'cross_validation_results.csv')
        self.assertTrue(cv.filter(regex=r'^split\d+_test_score').shape[1]==5)
        self.assertTrue(cv.mean_test_score.between(0,1).all())
        counts = cv[cv.stage=='initial'].groupby(['model','mode']).size()
        self.assertEqual(len(counts),16)
        self.assertTrue(counts.eq(30).all())
        self.assertEqual(cv[cv.stage=='fine'].model.nunique(),3)
        scores = pd.read_csv(OUT/'model_comparison.csv')
        self.assertTrue(scores[['TN','FP','FN','TP']].sum(axis=1).eq(len(self.test)).all())
        self.assertTrue(scores[scores['mode']=='Supervised'].pseudo_labels.eq(0).all())
        ssl = scores[scores['mode']=='SSL'].set_index('model')
        self.assertEqual(set(ssl.index),set(s.SETTINGS))
        logs = pd.read_csv(OUT/'pseudo_labels.csv')
        for name,r in ssl.iterrows():
            part = logs[logs.model==name]
            self.assertGreater(r.pseudo_labels,0)
            self.assertEqual(r.pseudo_labels,part.Bot.sum()+part.Human.sum())
            self.assertEqual(part.remaining.iloc[-1]+r.pseudo_labels,len(s.pool_for(self.y,self.groups,self.dev)))
        winner = json.loads((OUT/'best_parameters.json').read_text())['winner']
        self.assertAlmostEqual(ssl.loc[winner,'cv_f1'],ssl.cv_f1.max())
        saved = joblib.load(ROOT/'Models/best_model.joblib')
        test_frame = self.df.iloc[self.test][['Message','Email','Phone Number']]
        predictions = saved.predict(test_frame)
        self.assertAlmostEqual(f1_score(self.y[self.test],predictions,average='macro'), ssl.loc[winner,'macro_f1'])


if __name__ == '__main__':
    unittest.main()
