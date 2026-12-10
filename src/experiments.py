#this would run for all of the training sets. The IMDb the Rotten tomatoes and IMDb +RT
#to prevent data leakage, itll be tune each model on train/ val  then retrain the best congis on train+cal and score once
#on untouched test sets (IMDb and RT)
import time

import numpy as np
import pandas as pd

import config
from src import evaluate as ev
from src.models import describe, make_model, make_vectorizer

TRAIN_SETS = {"imdb": ["imdb"], "rt": ["rt"], "imdb+rt": ["imdb", "rt"]}
TEST_SETS = ["imdb", "rt"]
MODELS = ["majority", "nb baseline", "nb tuned", "logreg tuned", "rf tuned"]
TUNED = {"naive_bayes": "nb tuned", "logistic_regression": "logreg tuned", "random_forest": "rf tuned"}


def rows(df, families, split):
    return df[df["family"].isin(families) & (df["split"] == split)]


def limit_rows(X, y, max_rows):
    #shortcut to keep the training run from taking too long when its running on the full dataset
    if max_rows is None or X.shape[0] <= max_rows:
        return X, y
    keep = np.sort(np.random.default_rng(config.SEED).choice(X.shape[0], max_rows, replace=False))
    return X[keep], y[keep]


def fit(name, params, X, y, rf_rows):
    if name == "random_forest":
        X, y = limit_rows(X, y, rf_rows)
    return make_model(name, params).fit(X, y)


def tune(train, val, rf_rows, log):
    # try every config on the validation split
    results = []
    for ngram in config.NGRAMS:
        vec = make_vectorizer(ngram)
        #only trains on the row
        X_train = vec.fit_transform(train["text"])
        X_val = vec.transform(val["text"])
        for name, ng, params in config.GRID:
            if ng != ngram:
                continue
            start = time.time()
            model = fit(name, params, X_train, train["label"].to_numpy(), rf_rows)
            s = ev.scores(val["label"], model.predict(X_val))
            results.append({"model": name, "ngram": ngram, "params": params,
                            "config": describe(name, ngram, params), **s,
                            "seconds": round(time.time() - start, 1)})
            log(f"    {describe(name, ngram, params):<62} val macro-f1 = {s['macro_f1']:.3f}")
    return pd.DataFrame(results)


def run_train_set(df, name, rf_rows, log):
    families = TRAIN_SETS[name]
    train, val = rows(df, families, "train"), rows(df, families, "val")
    log(f"\n== train on {name}: {len(train):,} train rows, {len(val):,} val rows")
    grid = tune(train, val, rf_rows, log)
    grid.insert(0, "train_set", name)
    #keeps the baseline and best configuration per model type
    picked = {"majority": ("majority", "uni", {}), "nb baseline": config.BASELINE}
    for model_type, label in TUNED.items():
        best = grid[grid["model"] == model_type].sort_values("macro_f1").iloc[-1]
        picked[label] = (model_type, best["ngram"], best["params"])
    winner = TUNED[grid.sort_values("macro_f1").iloc[-1]["model"]]
    log(f"    best on val: {winner} = {describe(*picked[winner])}")

    #retrain on train and val the evaluate once on each test set
    train_val = pd.concat([train, val])
    tests = {t: rows(df, [t], "test") for t in TEST_SETS}
    preds = {t: {} for t in TEST_SETS}
    fitted, vectors = {}, {}
    for label in MODELS:
        model_type, ngram, params = picked[label]
        if ngram not in vectors:
            vec = make_vectorizer(ngram)
            vectors[ngram] = (vec, vec.fit_transform(train_val["text"]))
        vec, X = vectors[ngram]
        model = fit(model_type, params, X, train_val["label"].to_numpy(), rf_rows)
        fitted[label] = (vec, model)
        for t, test in tests.items():
            if len(test):
                preds[t][label] = model.predict(vec.transform(test["text"]))
    return grid, picked, winner, tests, preds, fitted


def top_terms(vec, model, k=12):
    # the top words with the highest logistic regression weights per genre
    words = np.array(vec.get_feature_names_out())
    return pd.DataFrame([{"genre": g, "top_terms": ", ".join(words[np.argsort(model.coef_[i])[::-1][:k]])}
                         for i, g in enumerate(model.classes_)])


def run_all(df, out, full, log):
    rf_rows = config.RF_MAX_ROWS if full else None
    grids, metrics, genre_rows, cross = [], [], [], {}

    for name in TRAIN_SETS:
        grid, picked, winner, tests, preds, fitted = run_train_set(df, name, rf_rows, log)
        grids.append(grid)
        cross[name] = {}
        tag = name.replace("+", "_")

        for t, test in tests.items():
            if not preds[t]:
                continue
            setting = f"{name} -> {t}"
            y = test["label"].to_numpy()
            ci = ev.bootstrap(y, preds[t], baseline="nb baseline")
            for label, p in preds[t].items():
                metrics.append({"setting": setting, "train_set": name, "test_set": t, "model": label,
                                "config": describe(*picked[label]), "picked_on_val": label == winner,
                                **ev.scores(y, p), **ci[label]})
                g = ev.per_genre(y, p)
                g.insert(0, "model", label)
                g.insert(0, "setting", setting)
                genre_rows.append(g)
            cross[name][t] = ev.scores(y, preds[t][winner])["macro_f1"]

            ev.plot_confusion(y, preds[t][winner], f"{winner}: train {name}, test {t} (n={len(y):,})",
                              out / f"confusion_{tag}_to_{t}.png")
            pred_table = test[["key", "source", "title", "label"]].rename(columns={"label": "true"})
            pred_table = pred_table.assign(**preds[t])
            pred_table.to_csv(out / f"predictions_{tag}_to_{t}.csv", index=False)

            # pulls a small handful of incorrect predictions from IMDb tes set so we can review and see why the model got it wrong
            if name == "imdb" and t == "imdb":
                wrong = pred_table[pred_table["true"] != pred_table[winner]]
                wrong = wrong.sample(n=min(30, len(wrong)), random_state=config.SEED)
                wrong = wrong.merge(test[["key", "text"]], on="key")
                wrong["text"] = wrong["text"].str[:220]
                wrong[["title", "true", winner, "text"]].to_csv(out / "error_examples_imdb.csv", index=False)

        top_terms(*fitted["logreg tuned"]).to_csv(out / f"top_terms_logreg_{tag}.csv", index=False)

    grid_all = pd.concat(grids, ignore_index=True).astype({"params": str})
    grid_all.to_csv(out / "validation_grid.csv", index=False)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    pd.concat(genre_rows).to_csv(out / "test_per_genre.csv", index=False)
    cross = pd.DataFrame(cross).T[TEST_SETS]
    cross.to_csv(out / "cross_domain_macro_f1.csv")
    ev.plot_models(metrics, out / "model_comparison.png")
    ev.plot_cross(cross, out / "cross_domain_heatmap.png")
    return metrics, cross
