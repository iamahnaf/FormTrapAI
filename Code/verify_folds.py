"""Independently replay selected configurations without access to holdout outcomes."""
import warnings
import ssl_models as s
from sklearn.exceptions import ConvergenceWarning
from joblib import Parallel, delayed


def replay(name, mode, params, X, y, groups, train, valid, pool, fold):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
        estimator, log, _ = s.train_model(name,params,X,y,groups,train,pool,mode=='SSL')
        score = s.f1_score(y[valid],estimator.predict(X[valid]),average='macro')
    return dict(model=name,mode=mode,fold=fold,macro_f1=score,
                accepted=sum(r['Human']+r['Bot'] for r in log))


def verify():
    choices = s.json.loads((s.OUT/'best_parameters.json').read_text())['parameters']
    results = s.pd.read_csv(s.OUT/'model_comparison.csv')
    df = s.read_data()
    y, groups = s.labels(df),s.group_ids(df)
    dev,_,folds = s.split_data(y,groups)
    nums = s.numeric_features(df)
    rows = []
    with Parallel(n_jobs=4) as run:
        for i,(a,b) in enumerate(folds):
            train,valid = dev[a],dev[b]
            pool = s.pool_for(y,groups,train)
            matrices = {p:s.encode(df.Message.fillna(''),nums,train,p)[2] for p in s.TEXT}
            jobs = [delayed(replay)(*key.split(' / '), p, matrices[p['profile']],y,groups,train,valid,pool,i+1)
                    for key,p in choices.items()]
            rows.extend(run(jobs))
    check = s.pd.DataFrame(rows)
    actual = check.groupby(['model','mode']).macro_f1.mean()
    expected = results.set_index(['model','mode']).cv_f1
    s.np.testing.assert_allclose(actual,expected.loc[actual.index],atol=1e-9)
    check.to_csv(s.OUT/'fold_audit.csv',index=False)
    print('All selected fold scores reproduced without convergence warnings.')


if __name__=='__main__':
    verify()
