"""Fold-local feature extraction and grouped self-training for form submissions."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import json
import time
import tempfile
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Results'
SEED = 42
TEXT = ['word500', 'bigram1000', 'char2000', 'word5000']
SETTINGS = {
    'Logistic Regression': dict(C=[.1, 1, 10, 100], class_weight=[None, 'balanced']),
    'SGD': dict(alpha=[.0001, .001, .01], penalty=['l2','l1'], learning_rate=['optimal','adaptive'], class_weight=[None,'balanced']),
    'Complement NB': dict(alpha=[.001,.01,.1,.5,1,2], norm=[True,False]),
    'Linear SVM': dict(C=[.01,.1,1,10,100], class_weight=[None,'balanced']),
    'Random Forest': dict(n_estimators=[20,40], max_depth=[8,16,None], min_samples_leaf=[1,3], max_features=['sqrt','log2'], class_weight=[None,'balanced']),
    'Extra Trees': dict(n_estimators=[20,40], max_depth=[8,16,None], min_samples_leaf=[1,3], max_features=['sqrt','log2'], class_weight=[None,'balanced']),
    'XGBoost': dict(n_estimators=[15,30], max_depth=[3,5], learning_rate=[.1,.25], reg_lambda=[1,3], scale_pos_weight=[.22,1]),
    'LightGBM': dict(n_estimators=[15,30], max_depth=[3,5], learning_rate=[.1,.25], reg_lambda=[1,3], class_weight=[None,'balanced'])
}
SSL = dict(threshold=[.75,.8,.85,.9,.95,.99], rounds=[5,10,20])


def read_data():
    src = ROOT / 'Data/data.xlsx'
    if src.exists():
        return pd.read_excel(src)
    return pd.read_csv(ROOT / 'Data/dataset.csv', usecols=['Message','Phone Number','Email','URL-honeypot'])


def labels(df):
    filled = df['URL-honeypot'].fillna('').astype(str).str.strip().ne('')
    return np.where(filled, 1, np.where(np.arange(len(df)) < 1906, 0, -1))


def group_ids(df):
    msg = df.Message.fillna('').str.lower().str.split().str.join(' ')
    return pd.factorize(msg)[0]


def numeric_features(frame):
    email = frame['Email'].fillna('').astype(str)
    phone = frame['Phone Number'].fillna('').astype(str)
    msg = frame['Message'].fillna('').astype(str)
    length = msg.str.len().clip(lower=1)
    return pd.DataFrame({
        'Email_len': email.str.len(),
        'has_numbers_email': email.str.contains(r'\d').astype(int),
        'is_free_domain': email.str.contains('gmail|yahoo|hotmail').astype(int),
        'phone_len': phone.str.len(),
        'msg_len': msg.str.len(),
        'num_links': msg.str.count('http'),
        'num_special_chars': msg.str.count(r'[!@#$%^&*()]'),
        'word_count': msg.str.count(r'\S+'),
        'digit_ratio': msg.str.count(r'\d') / length,
        'uppercase_ratio': msg.str.count('[A-Z]') / length,
        'url_present': msg.str.contains(r'https?://|www\.', case=False).astype(int)
    })


def encode(messages, numbers, train, profile):
    analyzer, grams, limit = {
        'word500': ('word',(1,1),500), 'bigram1000': ('word',(1,2),1000),
        'char2000': ('char_wb',(3,4),2000), 'word5000': ('word',(1,1),5000)
    }[profile]
    tf = TfidfVectorizer(analyzer=analyzer, ngram_range=grams, max_features=limit,
                         min_df=2, sublinear_tf=True, dtype=np.float32)
    tf.fit(messages.iloc[train])
    scaler = MaxAbsScaler().fit(numbers.iloc[train])
    matrix = hstack([tf.transform(messages), csr_matrix(scaler.transform(numbers))],
                    format='csr', dtype=np.float32)
    return tf, scaler, matrix


def split_data(y, groups):
    labeled = np.flatnonzero(y >= 0)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    a,b = next(cv.split(labeled, y[labeled], groups[labeled]))
    dev, test = labeled[a], labeled[b]
    folds = list(cv.split(dev, y[dev], groups[dev]))
    assert not set(groups[dev]) & set(groups[test])
    for i,j in folds:
        assert not set(groups[dev[i]]) & set(groups[dev[j]])
        assert len(np.unique(y[dev[j]])) == 2
    return dev, test, folds


def pool_for(y, groups, train):
    blocked = np.setdiff1d(np.flatnonzero(y >= 0), train)
    pool = np.flatnonzero((y == -1) & ~np.isin(groups,groups[blocked]))
    assert not np.intersect1d(groups[pool], groups[blocked]).size
    return pool


def classifier(name, params, groups):
    args = dict(random_state=SEED, **params)
    if name == 'Logistic Regression':
        return LogisticRegression(solver='liblinear', max_iter=1500, **args)
    if name == 'SGD':
        return SGDClassifier(loss='log_loss', eta0=.01, max_iter=6000, **args)
    if name == 'Complement NB':
        return ComplementNB(**params)
    if name == 'Linear SVM':
        # A duplicate group stays in one calibration fold.
        from sklearn.model_selection import GroupKFold
        cv = list(GroupKFold(3).split(groups, groups=groups))
        return CalibratedClassifierCV(LinearSVC(dual=False, max_iter=20000, **args), cv=cv, ensemble=False)
    if name == 'XGBoost':
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method='hist', n_jobs=1, max_bin=32, **args)
    if name == 'LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_jobs=1, verbosity=-1, force_col_wise=True, **args)
    return {'Random Forest':RandomForestClassifier, 'Extra Trees':ExtraTreesClassifier}[name](n_jobs=1, **args)


def train_model(name, params, X, y, groups, train, pool, semi):
    """Only real labels initialize the model. Each call owns its pseudo-labels."""
    options = {k:params[k] for k in SETTINGS[name]}
    ids, targets = train.copy(), y[train].copy()
    log, initial = [], np.array([])
    for step in range(params.get('rounds',0) + 1):
        model = classifier(name, options, groups[ids])
        model.fit(X[ids], targets)
        if not semi or step == params['rounds'] or not len(pool):
            break
        prob = model.predict_proba(X[pool])
        confidence, pred = prob.max(axis=1), prob.argmax(axis=1)
        if step == 0:
            initial = confidence
        keep = confidence >= params['threshold']
        new = pred[keep]
        log.append(dict(iteration=step+1, Human=int((new==0).sum()), Bot=int(new.sum()),
                        remaining=int((~keep).sum())))
        if not len(new):
            break
        ids = np.r_[ids, pool[keep]]
        targets = np.r_[targets, new]
        pool = pool[~keep]
    return model, log, initial


class Trial(ClassifierMixin, BaseEstimator):
    """SearchCV receives row indices; fold matrices are fitted on those exact IDs."""
    def __init__(self, name, semi, **params):
        self.name, self.semi, self.params = name, semi, params

    def get_params(self, deep=True):
        return dict(name=self.name, semi=self.semi, **self.params)

    def set_params(self, **params):
        self.params.update(params)
        return self

    def fit(self, rows, targets):
        ids = rows.ravel()
        prefix, pool = CACHE[tuple(ids)]
        self.X = joblib.load(prefix+self.params['profile'], mmap_mode='r')
        assert np.array_equal(targets, Y[ids])
        self.model, _, _ = train_model(self.name, self.params, self.X, Y, GROUPS, ids, pool, self.semi)
        self.classes_ = np.array([0,1])
        return self

    def predict(self, rows):
        return self.model.predict(self.X[rows.ravel()])


def slug(name):
    return name.lower().replace(' ', '_')


def search(name, semi, context, grid=None):
    global CACHE, Y, GROUPS
    CACHE, Y, GROUPS, dev, folds = context
    stage = 'fine' if grid else 'initial'
    path = OUT / f"{slug(name)}_{'ssl' if semi else 'base'}_{stage}.csv"
    if path.exists():
        return pd.read_csv(path)
    est = Trial(name, semi)
    args = dict(cv=folds, scoring='f1_macro', refit=False, error_score='raise', n_jobs=1)
    if grid:
        tuner = GridSearchCV(est, grid, **args)
    else:
        space = dict(SETTINGS[name], profile=TEXT, **(SSL if semi else {}))
        tuner = RandomizedSearchCV(est, space, n_iter=30, random_state=SEED, **args)
    tuner.fit(dev[:,None], Y[dev])
    result = pd.DataFrame(tuner.cv_results_)
    result = result[['params','mean_test_score','std_test_score','mean_fit_time']+
                    [f'split{i}_test_score' for i in range(5)]].copy()
    result['params'] = result.params.map(lambda p: json.dumps(p, default=lambda x:x.item()))
    result = result.assign(model=name, mode='SSL' if semi else 'Supervised', stage=stage)
    tmp = path.with_suffix('.tmp')
    result.to_csv(tmp,index=False)
    tmp.replace(path)
    print(name, semi, stage, result.mean_test_score.max(), flush=True)
    return result


def prepare(folder, messages, numbers, train, idx):
    prefix = str(Path(folder)/str(idx))
    for profile in TEXT:
        X = encode(messages, numbers, train, profile)[2]
        joblib.dump(X, prefix+profile)
    return prefix


def experiment(df, workers=5):
    import hashlib
    from joblib import Parallel, delayed
    OUT.mkdir(exist_ok=True)
    y, groups = labels(df), group_ids(df)
    dev, test, folds = split_data(y,groups)
    messages, numbers = df.Message.fillna(''), numeric_features(df)
    key = hashlib.sha256(Path(__file__).read_bytes()+pd.util.hash_pandas_object(
        numbers.assign(message=messages, label=y)).values.tobytes()).hexdigest()
    # Different inputs or training code invalidate every search checkpoint.
    marker = OUT/'experiment.txt'
    if not marker.exists() or marker.read_text()!=key:
        for name in SETTINGS:
            for mode in ['ssl','base']:
                for stage in ['initial','fine']:
                    (OUT/f'{slug(name)}_{mode}_{stage}.csv').unlink(missing_ok=True)
        marker.write_text(key)
    tasks = [(n,s) for s in [True,False] for n in
             ['Extra Trees','Random Forest','Linear SVM','XGBoost','LightGBM','SGD','Logistic Regression','Complement NB']]
    if (OUT/'cross_validation_results.csv').exists() and (OUT/'completed.txt').exists() and (OUT/'completed.txt').read_text()==key:
        return pd.read_csv(OUT/'cross_validation_results.csv')
    with tempfile.TemporaryDirectory() as folder:
        trains = [dev[a] for a,b in folds]
        prefixes = Parallel(n_jobs=min(3,workers))(delayed(prepare)(
            folder,messages,numbers,t,i) for i,t in enumerate(trains))
        cache = {tuple(t):(p,pool_for(y,groups,t)) for t,p in zip(trains,prefixes)}
        ctx = cache,y,groups,dev,folds
        runs = Parallel(n_jobs=workers,verbose=10,batch_size=1)(
            delayed(search)(n,s,ctx) for n,s in tasks)
        initial = pd.concat(runs)
        top = initial[initial['mode']=='SSL'].sort_values('mean_test_score',ascending=False).drop_duplicates('model').head(3)
        refine = []
        for _,row in top.iterrows():
            p = json.loads(row.params)
            first = next(iter(SETTINGS[row.model]))
            grid = {k:[v] for k,v in p.items()}
            grid[first] = SETTINGS[row.model][first]
            grid['threshold'] = sorted(set([p['threshold'],max(.7,p['threshold']-.025),min(.995,p['threshold']+.025)]))
            refine.append(delayed(search)(row.model,True,ctx,grid))
        runs.extend(Parallel(n_jobs=3)(refine))
    results = pd.concat(runs,ignore_index=True)
    results.to_csv(OUT/'cross_validation_results.csv',index=False)
    (OUT/'completed.txt').write_text(key)
    return results
