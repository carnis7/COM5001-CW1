"""
modelling.py - Section 4: train, evaluate and explain the pricing models.

Scenario A: 5-fold KFold (random)          - familiar car models
Scenario B: 5-fold GroupKFold by car model  - car models never seen in training

Models: naive baseline, ridge regression, random forest, LightGBM (tuned), plus a LightGBM
variant without the car-model feature ("specs only") and, as a supplementary check, LightGBM
with native categorical handling.
Outputs (in outputs/):
  cv_results.csv, cv_results_by_fold.csv, oof_predictions.csv, lgbm_tuning.csv,
  error_by_price_band.csv, shap_importance.csv,
  fig4_model_comparison.png, fig5_actual_vs_predicted.png, fig6_shap_importance.png
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from data_prep import CATEGORICAL, NUMERIC, GroupMedianImputer, build_dataset  # noqa: E402

SEED = 42
FEATURES = NUMERIC + CATEGORICAL
OUT = Path("outputs")
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ----------------------------------------------------------------------------- models
class NaiveBaseline(BaseEstimator, RegressorMixin):
    """'Look-up' pricing a dealer could do by hand: median log price of the same
    brand + model + year in training data; falls back to brand + year, then year."""

    def fit(self, X, y):
        d = pd.DataFrame(X).assign(y=y)
        self.by_model_ = d.groupby(["brand", "model", "age"])["y"].median()
        self.by_brand_ = d.groupby(["brand", "age"])["y"].median()
        self.by_age_ = d.groupby("age")["y"].median()
        self.overall_ = float(np.median(y))
        return self

    def predict(self, X):
        X = pd.DataFrame(X)
        p = pd.Series(self.by_model_.reindex(pd.MultiIndex.from_frame(X[["brand", "model", "age"]])).values, index=X.index)
        p = p.fillna(pd.Series(self.by_brand_.reindex(pd.MultiIndex.from_frame(X[["brand", "age"]])).values, index=X.index))
        p = p.fillna(X["age"].map(self.by_age_)).fillna(self.overall_)
        return p.values


class ToCategory(BaseEstimator, TransformerMixin):
    """Keep the feature columns and cast categoricals to pandas 'category' with the categories
    seen in training; categories unseen in training become missing (NaN) at prediction time."""

    def fit(self, X, y=None):
        self.cats_ = {c: pd.Index(sorted(pd.Series(X[c]).dropna().unique())) for c in CATEGORICAL}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)[FEATURES].copy()
        for c in CATEGORICAL:
            X[c] = pd.Categorical(X[c].astype(object), categories=self.cats_[c])
        return X


def tree_preprocessor():
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    return ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", enc, CATEGORICAL)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def make_model(name, lgbm_params=None):
    imputer = ("impute", GroupMedianImputer())
    if name == "Baseline (look-up median)":
        return NaiveBaseline()
    if name == "Ridge regression":
        pre = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
        return Pipeline([imputer, ("pre", pre), ("model", RidgeCV(alphas=np.logspace(-3, 2, 11)))])
    if name == "Random forest":
        return Pipeline([imputer, ("pre", tree_preprocessor()),
                         ("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                         n_jobs=-1, random_state=SEED))])
    if name == "LightGBM":
        params = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, random_state=SEED, verbose=-1)
        params.update(lgbm_params or {})
        return Pipeline([imputer, ("pre", tree_preprocessor()), ("model", lgb.LGBMRegressor(**params))])
    if name == "LightGBM (specs only)":
        # same model but WITHOUT the car-model name: relies on brand + specification only
        params = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, random_state=SEED, verbose=-1)
        params.update(lgbm_params or {})
        cats = [c for c in CATEGORICAL if c != "model"]
        pre = ColumnTransformer([("num", "passthrough", NUMERIC),
                                 ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats)])
        return Pipeline([imputer, ("pre", pre), ("model", lgb.LGBMRegressor(**params))])
    if name == "LightGBM (native categorical)":
        # supplementary: LightGBM's own categorical splits instead of ordinal codes
        params = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, random_state=SEED, verbose=-1)
        params.update(lgbm_params or {})
        return Pipeline([imputer, ("pre", ToCategory()), ("model", lgb.LGBMRegressor(**params))])
    raise ValueError(name)


MODELS = ["Baseline (look-up median)", "Ridge regression", "Random forest", "LightGBM", "LightGBM (specs only)"]
SUPPLEMENTARY = ["LightGBM (native categorical)"]


# ----------------------------------------------------------------------------- tuning
def tune_lightgbm(X, y):
    """Random search over key LightGBM hyperparameters, 3-fold CV on a 30% sample
    (kept small for run time; the slight optimism this introduces is noted in Section 5)."""
    sample = X.sample(frac=0.3, random_state=SEED).index
    grid = {
        "model__num_leaves": [31, 63, 127, 255],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__n_estimators": [500, 1000, 1500],
        "model__min_child_samples": [10, 20, 50],
        "model__subsample": [0.8, 1.0], "model__subsample_freq": [1],
        "model__colsample_bytree": [0.8, 1.0],
    }
    search = RandomizedSearchCV(make_model("LightGBM"), grid, n_iter=12, cv=KFold(3, shuffle=True, random_state=SEED),
                                scoring="neg_mean_absolute_error", random_state=SEED, n_jobs=1)
    search.fit(X.loc[sample], y[X.index.get_indexer(sample)])
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(OUT / "lgbm_tuning.csv", index=False)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print("Best LightGBM params:", best)
    return best


# ----------------------------------------------------------------------------- evaluation
def metrics(y_log, p_log):
    yt, pt = np.exp(y_log), np.exp(p_log)
    return {"MAE": mean_absolute_error(yt, pt), "RMSE": np.sqrt(mean_squared_error(yt, pt)),
            "MAPE": np.mean(np.abs(pt - yt) / yt) * 100, "R2_log": r2_score(y_log, p_log)}


def cross_validate(df, lgbm_params):
    X, y, groups = df[FEATURES], df["log_price"].values, df["brand_model"].values
    scenarios = {"A: familiar models": KFold(5, shuffle=True, random_state=SEED),
                 "B: unseen models": GroupKFold(5)}
    rows, oof = [], []
    for scen, cv in scenarios.items():
        splits = list(cv.split(X, y, groups))
        for name in MODELS + SUPPLEMENTARY:
            t = time.time()
            pred = np.zeros(len(y))
            for k, (tr, te) in enumerate(splits):
                m = make_model(name, lgbm_params).fit(X.iloc[tr], y[tr])
                pred[te] = m.predict(X.iloc[te])
                rows.append({"scenario": scen, "model": name, "fold": k + 1, **metrics(y[te], pred[te])})
            oof.append(pd.DataFrame({"scenario": scen, "model": name, "row": np.arange(len(y)),
                                     "actual": np.exp(y), "predicted": np.exp(pred)}))
            r = pd.DataFrame(rows).query("scenario == @scen and model == @name")
            print(f"{scen:20s} {name:26s} MAE £{r.MAE.mean():,.0f} ± {r.MAE.std():,.0f}  "
                  f"MAPE {r.MAPE.mean():.1f}%  R2 {r.R2_log.mean():.3f}  ({time.time() - t:.0f}s)")
    folds = pd.DataFrame(rows)
    summary = folds.groupby(["scenario", "model"], sort=False).agg(
        MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"), RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
        MAPE_mean=("MAPE", "mean"), MAPE_sd=("MAPE", "std"), R2_log_mean=("R2_log", "mean"),
        R2_log_sd=("R2_log", "std")).reset_index()
    return folds, summary, pd.concat(oof, ignore_index=True)


def error_by_price_band(oof, df):
    lg = oof[oof.model == "LightGBM"].copy()
    lg["listings_of_model"] = df["brand_model"].map(df["brand_model"].value_counts()).values[lg.row]
    lg["abs_pct_err"] = (lg.predicted - lg.actual).abs() / lg.actual * 100
    lg["price_band"] = pd.cut(lg.actual, [0, 10000, 20000, 40000, np.inf],
                              labels=["Under £10k", "£10k–£20k", "£20k–£40k", "Over £40k"])
    lg["model_size"] = pd.cut(lg.listings_of_model, [0, 9, 99, 999, np.inf],
                              labels=["<10 listings", "10–99", "100–999", "1,000+"])
    band = lg.groupby(["scenario", "price_band"], observed=True).agg(
        n=("actual", "size"), MAPE=("abs_pct_err", "mean"), within_10pct=("abs_pct_err", lambda s: (s <= 10).mean() * 100))
    size = lg.groupby(["scenario", "model_size"], observed=True).agg(n=("actual", "size"), MAPE=("abs_pct_err", "mean"))
    return band.round(1), size.round(1), lg


# ----------------------------------------------------------------------------- figures
def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlecolor": INK, "savefig.dpi": 200, "savefig.bbox": "tight"})


def fig_model_comparison(summary, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    scen = summary.scenario.unique()
    y = np.arange(len(MODELS))
    h = 0.36
    for i, (s, colour) in enumerate(zip(scen, [BLUE, ORANGE])):
        d = summary[summary.scenario == s].set_index("model").loc[MODELS]
        pos = y + (i - 0.5) * (h + 0.04)
        ax.barh(pos, d.MAE_mean, height=h, color=colour, label=f"Scenario {s}",
                xerr=d.MAE_sd, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        for p, v, sd in zip(pos, d.MAE_mean, d.MAE_sd):
            ax.text(v + sd + 60, p, f"£{v:,.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, MODELS)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"£{v:,.0f}"))
    ax.set_xlabel("Mean absolute error (lower is better); bars show ±1 SD across 5 folds")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, summary.MAE_mean.max() + summary.MAE_sd.max() + 900)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK2)
    ax.set_title("Figure 4: Error roughly triples on unseen models; dropping the model name helps there",
                 loc="left", fontsize=10, fontweight="bold", pad=26)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_actual_vs_predicted(oof, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    lim = 80
    for ax, s in zip(axes, oof.scenario.unique()):
        d = oof[(oof.model == "LightGBM") & (oof.scenario == s)]
        hb = ax.hexbin(d.actual / 1000, d.predicted / 1000, gridsize=60, extent=(0, lim, 0, lim),
                       bins="log", cmap="Blues", mincnt=1, linewidths=0)
        ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--")
        ax.set(xlim=(0, lim), ylim=(0, lim), title=f"Scenario {s}", xlabel="Actual price (£ thousands)")
        ax.title.set_fontsize(10)
        ax.grid(False)
    axes[0].set_ylabel("Predicted price (£ thousands)")
    cb = fig.colorbar(hb, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Listings per hexagon (log scale)", color=INK2)
    fig.suptitle("Figure 5: LightGBM predictions vs actual prices (out-of-fold, cars under £80k)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.savefig(out); plt.close(fig)


def shap_importance(df, lgbm_params, out_png):
    import shap
    X = df[FEATURES]
    model = make_model("LightGBM", lgbm_params).fit(X, df["log_price"].values)
    Xt = model[:-1].transform(X.sample(5000, random_state=SEED))
    sv = shap.TreeExplainer(model[-1]).shap_values(Xt)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=Xt.columns).sort_values()
    # mean |SHAP| on log scale -> approximate average % effect on price
    pct = (np.exp(imp) - 1) * 100
    pct.sort_values(ascending=False).round(1).to_frame("mean_abs_effect_pct").to_csv(OUT / "shap_importance.csv")
    labels = {"engineSize": "Engine size", "age": "Age", "mileage": "Mileage", "mpg": "Fuel economy (mpg)",
              "tax": "Road tax", "model": "Car model", "brand": "Brand", "transmission": "Transmission",
              "fuelType": "Fuel type"}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh([labels[c] for c in pct.index], pct.values, color=BLUE, height=0.6)
    for i, v in enumerate(pct.values):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Average effect on predicted price (mean |SHAP|, converted to %)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Figure 6: Engine size and age drive the valuations", loc="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
    return pct.sort_values(ascending=False)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    raw_dir = args[0] if args else "data/raw"
    OUT.mkdir(exist_ok=True)
    style()
    _, df, _ = build_dataset(raw_dir)
    if "--figures-only" in sys.argv:  # redraw figures from saved results without re-running CV
        import json
        best = json.loads((OUT / "best_params.json").read_text())
        summary, oof = pd.read_csv(OUT / "cv_results.csv"), pd.read_csv(OUT / "oof_predictions.csv")
        fig_model_comparison(summary, OUT / "fig4_model_comparison.png")
        fig_actual_vs_predicted(oof, OUT / "fig5_actual_vs_predicted.png")
        shap_importance(df, best, OUT / "fig6_shap_importance.png")
        sys.exit()
    best = tune_lightgbm(df[FEATURES], df["log_price"].values)
    import json
    (OUT / "best_params.json").write_text(json.dumps(best, default=float, indent=2))
    folds, summary, oof = cross_validate(df, best)
    folds.to_csv(OUT / "cv_results_by_fold.csv", index=False)
    summary.round(3).to_csv(OUT / "cv_results.csv", index=False)
    oof.to_csv(OUT / "oof_predictions.csv", index=False)
    band, size, _ = error_by_price_band(oof, df)
    band.to_csv(OUT / "error_by_price_band.csv"); size.to_csv(OUT / "error_by_model_size.csv")
    print(band, "\n", size)
    fig_model_comparison(summary, OUT / "fig4_model_comparison.png")
    fig_actual_vs_predicted(oof, OUT / "fig5_actual_vs_predicted.png")
    print(shap_importance(df, best, OUT / "fig6_shap_importance.png"))
