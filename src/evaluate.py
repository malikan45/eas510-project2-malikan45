# metrics, bootstrap confidence intervals, and plots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

import config

GENRES = config.GENRES


def scores(y_true, y_pred):
    #gets the accuracy plus macro precision, recall, and F1, this just treats all genres the same

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=GENRES,
                                                 average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p,
            "macro_recall": r, "macro_f1": f,
            "weighted_f1": f1_score(y_true, y_pred, labels=GENRES, average="weighted", zero_division=0),
            "n": len(y_true)}


def per_genre(y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=GENRES, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.loc[GENRES].reset_index(names="genre")


def fast_macro_f1(t, p, k):
    #compute macroF1 from integer labels this skips slow sklearn loops, which takes too long for processing
    cm = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return f1[cm.sum(1) > 0].mean()


def bootstrap(y_true, preds, baseline):
    #identical test resamples across models for paired confidence interval
    idx = {g: i for i, g in enumerate(GENRES)}
    t = np.array([idx[v] for v in y_true])
    codes = {m: np.array([idx[v] for v in p]) for m, p in preds.items()}
    rng = np.random.default_rng(config.SEED)
    boot = {m: [] for m in preds}
    for _ in range(config.N_BOOT):
        s = rng.integers(0, len(t), len(t))
        for m, c in codes.items():
            boot[m].append(fast_macro_f1(t[s], c[s], len(GENRES)))
    out = {}
    for m in preds:
        b, diff = np.array(boot[m]), np.array(boot[m]) - np.array(boot[baseline])
        out[m] = {"f1_ci_low": np.percentile(b, 2.5), "f1_ci_high": np.percentile(b, 97.5),
                  "diff_ci_low": np.percentile(diff, 2.5), "diff_ci_high": np.percentile(diff, 97.5)}
    return out


#takes care of the plots

def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=GENRES)
    #row should sum up to 1
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)  
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(GENRES)):
        for j in range(len(GENRES)):
            ax.text(j, i, f"{share[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7.5,
                    color="white" if share[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(GENRES)), GENRES, rotation=30, ha="right")
    ax.set_yticks(range(len(GENRES)), GENRES)
    ax.set_xlabel("predicted genre")
    ax.set_ylabel("true genre")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="share of true genre (row = recall)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_models(metrics, path):
    #takes different models side by side within each train and test setting
    settings = list(dict.fromkeys(metrics["setting"]))
    models = list(dict.fromkeys(metrics["model"]))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, m in enumerate(models):
        sub = metrics[metrics["model"] == m].set_index("setting").loc[settings]
        x = np.arange(len(settings)) + (i - (len(models) - 1) / 2) * w
        err = [sub["macro_f1"] - sub["f1_ci_low"], sub["f1_ci_high"] - sub["macro_f1"]]
        ax.bar(x, sub["macro_f1"], w, yerr=err, capsize=2, label=m)
    ax.set_xticks(range(len(settings)), [s.replace(" -> ", "\n-> ") for s in settings], fontsize=8)
    ax.set_ylabel("test macro-f1 (higher is better)")
    ax.set_ylim(0, 1)
    ax.set_title("test macro-f1 by model and train -> test setting (bars: bootstrap 95% ci)", fontsize=10)
    ax.legend(fontsize=8, ncol=5, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_genres(df, path):
    # post cleaning genre share per source
    t = df.groupby(["source", "label"]).size().unstack(fill_value=0).reindex(columns=GENRES, fill_value=0)
    share = t.div(t.sum(axis=1), axis=0)
    w = 0.8 / len(share)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (src, row) in enumerate(share.iterrows()):
        x = np.arange(len(GENRES)) + (i - (len(share) - 1) / 2) * w
        ax.bar(x, row.values, w, label=f"{src} (n={t.loc[src].sum():,})")
    ax.set_xticks(range(len(GENRES)), GENRES)
    ax.set_ylabel("share of movies")
    ax.set_title("genre mix after cleaning, by source", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cross(table, path):
    # the rows represent training datasets, the columns represent test datasets
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    im = ax.imshow(table.values, cmap="viridis", vmin=0, vmax=0.8)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v < 0.5 else "black")
    ax.set_xticks(range(table.shape[1]), [f"test: {c}" for c in table.columns])
    ax.set_yticks(range(table.shape[0]), [f"train: {r}" for r in table.index])
    ax.set_title("macro-f1 of the model picked on validation", fontsize=9)
    fig.colorbar(im, ax=ax, label="test macro-f1")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
