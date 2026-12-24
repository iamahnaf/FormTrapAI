"""Refit the selected pipelines, evaluate once, and export aggregate diagnostics."""
import ssl_models as s
from ssl_models import np, pd, json, joblib, time, ROOT, OUT, csr_matrix, hstack
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, f1_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
import warnings
warnings.filterwarnings('ignore', message='X does not have valid feature names, but LGBMClassifier.*')


def transform(frame, tf, scaler):
    values = scaler.transform(s.numeric_features(frame))
    return hstack([tf.transform(frame.Message.fillna('')), csr_matrix(values)],
                  format='csr', dtype=np.float32)


def eligible_candidates(df, results):
    """Reject empty SSL fits using development data only, before opening the holdout."""
    y, groups = s.labels(df), s.group_ids(df)
    dev, _, _ = s.split_data(y, groups)
    pool = s.pool_for(y, groups, dev)
    numbers = s.numeric_features(df)
    matrices, selected, audit = {}, [], []
    for (name, mode), block in results.groupby(['model','mode']):
        for _, row in block.sort_values('mean_test_score',ascending=False,kind='stable').iterrows():
            if mode == 'Supervised':
                selected.append(row)
                break
            p = json.loads(row.params)
            profile = p['profile']
            if profile not in matrices:
                matrices[profile] = s.encode(df.Message.fillna(''),numbers,dev,profile)[2]
            X = matrices[profile]
            model = s.classifier(name,{k:p[k] for k in s.SETTINGS[name]},groups[dev])
            model.fit(X[dev],y[dev])
            admitted = int((model.predict_proba(X[pool]).max(axis=1) >= p['threshold']).sum())
            audit.append(dict(model=name,params=row.params,cv_f1=row.mean_test_score,first_batch=admitted))
            if admitted:
                selected.append(row)
                break
        else:
            raise RuntimeError(f'No configuration accepted unlabeled examples for {name}')
    pd.DataFrame(audit).to_csv(OUT/'eligibility.csv',index=False)
    return pd.DataFrame(selected).sort_values('mean_test_score',ascending=False)


def fit_pair(df, chosen, name):
    """Refit one family on development data, without evaluating the holdout."""
    y, groups = s.labels(df), s.group_ids(df)
    dev, _, _ = s.split_data(y, groups)
    pool = s.pool_for(y, groups, dev)
    messages, numbers = df.Message.fillna(''), s.numeric_features(df)
    pair = chosen.loc[chosen.model == name].sort_values("mode", ascending=False)
    if sorted(pair["mode"]) != ["SSL", "Supervised"]:
        raise ValueError(f"Expected a supervised and SSL configuration for {name}")
    settings, models, rows, logs, hist = {}, {}, [], [], []
    for _, row in pair.iterrows():
        name, mode = row.model, row['mode']
        print(f"Training {name} | {mode} ...", flush=True)
        params = json.loads(row.params)
        key = name+' / '+mode
        settings[key] = params
        start = time.perf_counter()
        tf, scaler, X = s.encode(messages, numbers, dev, params['profile'])
        model, log, confidence = s.train_model(name, params, X, y, groups, dev, pool, mode=='SSL')
        assert mode != 'SSL' or sum(r['Human']+r['Bot'] for r in log)>0
        elapsed = time.perf_counter()-start
        pipe = Pipeline([('features',FunctionTransformer(transform,kw_args=dict(tf=tf,scaler=scaler))),
                         ('classifier',model)])
        models[key] = pipe
        sample = df.iloc[dev[:100]]
        pipe.predict(sample)
        times = []
        for _ in range(5):
            start = time.perf_counter()
            pipe.predict(sample)
            times.append((time.perf_counter()-start)*10)
        import io
        stream = io.BytesIO()
        joblib.dump(pipe,stream,compress=3)
        rows.append(dict(model=name, mode=mode, cv_f1=row.mean_test_score, cv_sd=row.std_test_score,
                         fit_s=elapsed, ms_per_row=np.median(times), size_kib=stream.tell()/1024,
                         pseudo_labels=sum(r['Human']+r['Bot'] for r in log)))
        logs.extend(dict(model=name,**r) for r in log)
        if len(confidence):
            count, edges = np.histogram(confidence, bins=np.linspace(.5,1,21))
            hist.extend(dict(model=name,left=x,count=n) for x,n in zip(edges,count))

        print(f"Finished {mode} | CV Macro F1 {row.mean_test_score:.4f}", flush=True)

    return dict(settings=settings, models=models, rows=rows, logs=logs, hist=hist)


def training_summary(pair):
    """Show the two selected scores and the actual number of examples added."""
    frame = pd.DataFrame(pair["rows"]).set_index("mode")
    return frame[["cv_f1", "cv_sd", "pseudo_labels"]].rename(columns={
        "cv_f1": "CV Macro F1", "cv_sd": "Fold SD", "pseudo_labels": "Pseudo-labels"
    }).round(4)


def evaluate(df, chosen, fitted=None):
    """Use notebook fits when supplied, or refit all families for standalone use."""
    if fitted is None:
        fitted = {name: fit_pair(df, chosen, name) for name in s.SETTINGS}

    missing = set(s.SETTINGS) - fitted.keys()
    if missing:
        raise ValueError("Run the missing training cells first: " + ", ".join(sorted(missing)))

    y = s.labels(df)
    _, test, _ = s.split_data(y, s.group_ids(df))
    numbers = s.numeric_features(df)
    models_dir = ROOT / "Models"
    models_dir.mkdir(exist_ok=True)

    settings, models, rows, logs, hist, reports = {}, {}, [], [], [], {}
    for name in s.SETTINGS:
        pair = fitted[name]
        settings.update(pair["settings"])
        models.update(pair["models"])
        rows.extend(row.copy() for row in pair["rows"])
        logs.extend(pair["logs"])
        hist.extend(pair["hist"])

    for _, candidate in chosen.iterrows():
        key = candidate.model + " / " + candidate["mode"]
        if settings.get(key) != json.loads(candidate.params):
            raise ValueError(f"Run the {candidate.model} cell again with the current settings.")

    # Keep original validation order for exports.
    order = dict(zip(zip(chosen.model, chosen["mode"]), range(len(chosen))))
    rows.sort(key=lambda row: order[row["model"], row["mode"]])
    rank = pd.DataFrame(rows)
    winner = rank[rank['mode']=='SSL'].sort_values(['cv_f1','ms_per_row','size_kib'],
                                                  ascending=[False,True,True]).iloc[0].model
    win_key = winner+' / SSL'
    best = models[win_key]
    joblib.dump(best,models_dir/'best_model.joblib',compress=3)
    (OUT/'best_parameters.json').write_text(json.dumps(dict(winner=winner,parameters=settings),indent=2))
    pd.DataFrame(logs).to_csv(OUT/'pseudo_labels.csv',index=False)
    pd.DataFrame(hist).to_csv(OUT/'confidence.csv',index=False)
    curves, errors = {}, []
    for row in rows:
        key = row['model']+' / '+row['mode']
        pipe = models[key]
        truth = y[test]
        pred = pipe.predict(df.iloc[test])
        score = pipe.predict_proba(df.iloc[test])[:,1]
        report = classification_report(truth,pred,target_names=['Human','Bot'],output_dict=True,zero_division=0)
        reports[key] = report
        tn,fp,fn,tp = confusion_matrix(truth,pred).ravel()
        row.update(accuracy=report['accuracy'], precision=report['Bot']['precision'],
                   recall=report['Bot']['recall'], macro_f1=report['macro avg']['f1-score'],
                   weighted_f1=report['weighted avg']['f1-score'],roc_auc=roc_auc_score(truth,score),
                   ap=average_precision_score(truth,score),TN=tn,FP=fp,FN=fn,TP=tp)
        if row['mode']=='SSL':
            curves[row['model']] = (roc_curve(truth,score)[:2],precision_recall_curve(truth,score)[:2])
        if key == win_key:
            loaded = joblib.load(models_dir/'best_model.joblib')
            np.testing.assert_allclose(loaded.predict_proba(df.iloc[test])[:,1],score)
            for label,mask in [('Human accepted', (truth==0)&(pred==0)),('Human flagged',(truth==0)&(pred==1)),
                               ('Bot missed',(truth==1)&(pred==0)),('Bot detected',(truth==1)&(pred==1))]:
                subset = numbers.iloc[test[mask]]
                errors.append(dict(outcome=label,count=len(subset),median_length=subset.msg_len.median(),
                                   url_share=subset.url_present.mean(),blank_share=subset.msg_len.eq(0).mean()))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUT/'model_comparison.csv',index=False)
    (OUT/'classification_reports.json').write_text(json.dumps(reports,indent=2))
    pd.DataFrame(errors).to_csv(OUT/'errors.csv',index=False)
    return winner, comparison, curves


def diagnostics(df, winner):
    """Learning curve on development folds and block permutation on the fixed holdout."""
    params = json.loads((OUT/'best_parameters.json').read_text())['parameters'][winner+' / SSL']
    y, groups = s.labels(df), s.group_ids(df)
    dev,test,folds = s.split_data(y,groups)
    numbers = s.numeric_features(df)
    learning = []
    for i,(tr,va) in enumerate(folds):
        full, valid = dev[tr],dev[va]
        cv = StratifiedGroupKFold(4,shuffle=True,random_state=42)
        chunks = [full[b] for a,b in cv.split(full,y[full],groups[full])]
        for n in range(1,5):
            ids = np.sort(np.concatenate(chunks[:n]))
            pool = s.pool_for(y,groups,ids)
            X = s.encode(df.Message.fillna(''),numbers,ids,params['profile'])[2]
            model = s.train_model(winner,params,X,y,groups,ids,pool,True)[0]
            learning.append(dict(fold=i+1,percent=n*25,labeled=len(ids),
                                 train=f1_score(y[ids],model.predict(X[ids]),average='macro'),
                                 validation=f1_score(y[valid],model.predict(X[valid]),average='macro')))
    pd.DataFrame(learning).to_csv(OUT/'learning_curve.csv',index=False)
    pipe = joblib.load(ROOT/'Models/best_model.joblib')
    matrix = pipe[0].transform(df.iloc[test])
    model = pipe[-1]
    baseline = f1_score(y[test],model.predict(matrix),average='macro')
    rng = np.random.default_rng(42)
    effects = []
    width = matrix.shape[1]-len(numbers.columns)
    for j,feature in enumerate(['Text TF-IDF',*numbers.columns]):
        lo,hi = (0,width) if j==0 else (width+j-1,width+j)
        drops = []
        for _ in range(10):
            perturbed = hstack([matrix[:,:lo],matrix[rng.permutation(len(test)),lo:hi],matrix[:,hi:]],format='csr')
            drops.append(baseline-f1_score(y[test],model.predict(perturbed),average='macro'))
        effects.append(dict(feature=feature,drop_mean=np.mean(drops),drop_sd=np.std(drops)))
    pd.DataFrame(effects).sort_values('drop_mean').to_csv(OUT/'importance.csv',index=False)
