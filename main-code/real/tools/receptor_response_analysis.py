"""M2OR within-receptor ranking and molecular-descriptor preference reversal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from real.tools import runtime as c
from real.tools.fit_calibration import DEFAULT_INPUT, load_inputs, sha256
from real.tools.prediction_analysis import ROOT, settings, write_csv

MIN_PANEL = 5
PRIOR_STRENGTH = 10

class Fold:
    """一个留出折所需的全部固定量（与属性是否打乱无关，只算一次）。"""

    def __init__(self, k, train, test, n_receptors):
        self.k = k
        self.tr_mi = train.mi.to_numpy()
        self.tr_y = train.Responsive.to_numpy()
        tr_ri = train.ri.to_numpy()
        # 受体 one-hot：给每个受体一个独立截距，吸收受体自身的响应倾向
        self.onehot = sparse.csr_matrix(
            (np.ones(len(train)), (np.arange(len(train)), tr_ri)), shape=(len(train), n_receptors))
        # 受体的平滑训练阳性率，用于分子层面的"面板校正"
        prior = self.tr_y.mean()
        positives = np.bincount(tr_ri, weights=self.tr_y, minlength=n_receptors)
        counts = np.bincount(tr_ri, minlength=n_receptors)
        rate = (positives + PRIOR_STRENGTH * prior) / (counts + PRIOR_STRENGTH)

        # A. 受体内面板：留出分子中同时有阳性和阴性的受体
        self.receptor_panels = []
        for _, rows in test.groupby("ri"):
            y = rows.Responsive.to_numpy()
            if 0 < y.sum() < len(y):
                self.receptor_panels.append((rows.mi.to_numpy(), y))

        # B. 分子层面：留出分子的面板校正后整体激活
        mols, adjusted, raw = [], [], []
        for mol, rows in test.groupby("mi"):
            if len(rows) >= MIN_PANEL:
                mols.append(mol)
                raw.append(rows.Responsive.mean())
                adjusted.append((rows.Responsive.to_numpy() - rate[rows.ri.to_numpy()]).mean())
        self.mols = np.array(mols)
        self.adjusted = np.array(adjusted)
        self.raw = np.array(raw)

def molecule_term(x, fold):
    """拟合可加模型，返回每个分子的属性项 F(i) 以及七个标准化系数。"""
    scaler = StandardScaler().fit(x[np.unique(fold.tr_mi)])
    xs = scaler.transform(x)
    design = sparse.hstack([sparse.csr_matrix(xs[fold.tr_mi]), fold.onehot], format="csr")
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(design, fold.tr_y)
    weights = model.coef_[0][:x.shape[1]]
    return xs @ weights, weights

def evaluate(x, folds):
    """在五个留出折上计算两类指标，返回合并结果和逐折明细。"""
    aucs, pair_weights, per_fold = [], [], []
    coefficients = []
    for fold in folds:
        score, weights = molecule_term(x, fold)
        coefficients.append(weights)
        fold_auc, fold_w = [], []
        for mols, y in fold.receptor_panels:
            ranks = rankdata(score[mols])
            n_pos = int(y.sum())
            n_neg = len(y) - n_pos
            fold_auc.append((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
            fold_w.append(n_pos * n_neg)
        rho_adjusted = spearmanr(score[fold.mols], fold.adjusted)[0]
        rho_raw = spearmanr(score[fold.mols], fold.raw)[0]
        per_fold.append(dict(fold=fold.k, receptors=len(fold_auc), molecules=len(fold.mols),
                             within_receptor_auc=float(np.mean(fold_auc)),
                             within_receptor_auc_pairweighted=float(np.average(fold_auc, weights=fold_w)),
                             spearman_adjusted=float(rho_adjusted), spearman_raw=float(rho_raw)))
        aucs.extend(fold_auc)
        pair_weights.extend(fold_w)
    pooled = dict(within_receptor_auc=float(np.mean(aucs)),
                  within_receptor_auc_pairweighted=float(np.average(aucs, weights=pair_weights)),
                  spearman_adjusted=float(np.mean([r["spearman_adjusted"] for r in per_fold])),
                  spearman_raw=float(np.mean([r["spearman_raw"] for r in per_fold])))
    return pooled, per_fold, np.array(coefficients)

def panels(t):
    groups = []
    for mol,rows in t.groupby("mi"):
        pos = rows.loc[rows.Responsive==1,"ri"].to_numpy()
        neg = rows.loc[rows.Responsive==0,"ri"].to_numpy()
        if len(pos) and len(neg):
            groups.append((mol,pos,neg))
    rectangles, pairs, counts = [], [], []
    for (i,p,n),(j,q,v) in combinations(groups,2):
        a,b = np.intersect1d(p,v),np.intersect1d(n,q)
        k=len(a)*len(b)
        if k:
            counts.append(k)
            pairs.append((i,j))
            rectangles.append(np.column_stack([np.full(k,i),np.full(k,j),np.repeat(a,len(b)),np.tile(b,len(a))]))
    rect = np.concatenate(rectangles).T if rectangles else np.empty((4,0),int)
    return groups, np.array(pairs,dtype=int).reshape(-1,2), np.array(counts,int), rect

def direction(scores, panel, additive=False):
    _,_,counts,rect = panel
    i,j,a,b = rect
    diff = (scores[i,a]-scores[i,b])-(scores[j,a]-scores[j,b])
    if additive and len(diff):
        assert np.max(np.abs(diff))<1e-10
    credits = (diff>1e-10).astype(float)+.5*(np.abs(diff)<=1e-10)
    starts=np.cumsum(counts)-counts
    return (np.add.reduceat(credits,starts)/counts if len(counts) else np.empty(0))

def fit_fold(m,p,train,test,panel,interaction,extra):
    x=StandardScaler().fit(m[np.unique(train.mi)]).transform(m)
    z=StandardScaler().fit(p[np.unique(train.ri)]).transform(p)
    v,w=x[train.mi],z[train.ri]
    blocks=[v,w]
    if interaction:
        blocks.append((v[:,:,None]*w[:,None,:]).reshape(len(train),-1))
    model=LogisticRegression(C=1.0,solver="lbfgs",max_iter=600,tol=1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model.fit(np.column_stack(blocks),train.Responsive)
    b=model.coef_[0]
    scores=model.intercept_[0]+(x@b[:7])[:,None]+(z@b[7:13])[None,:]
    if interaction:
        scores+=(x@b[13:].reshape(7,6))@z.T
    rank=direction(scores,panel,not interaction)
    if not extra:
        return rank,None
    xt,zt=x[test.mi],z[test.ri]
    inputs=[xt,zt]
    if interaction:
        inputs.append((xt[:,:,None]*zt[:,None,:]).reshape(len(test),-1))
    pred=scores[test.mi,test.ri]
    np.testing.assert_allclose(pred,model.decision_function(np.column_stack(inputs)),atol=1e-11)
    within=[roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],scores[i,np.r_[a,b]])
            for i,a,b in panel[0]]
    return rank,dict(auc=roc_auc_score(test.Responsive,pred),ap=average_precision_score(test.Responsive,pred),
                     bce=log_loss(test.Responsive,expit(pred)),within_mol_auc=np.mean(within),
                     n_iter=int(model.n_iter_[0]))

def molecule_splits(m, t):
    fold_ids = m.fold.to_numpy()[t.mi]
    return [(k, t[fold_ids != k], t[fold_ids == k]) for k in range(1, 6)]

def molecule_draws(size, reps):
    rng = np.random.default_rng(11243)
    targets = np.arange(size)
    for _ in range(reps):
        # Rejection sampling is uniform over derangements (cycles may have any length >= 2).
        while True:
            donors = rng.permutation(size)
            if np.all(donors != targets):
                yield donors
                break


def dataset():
    """Reuse calibration assay arrays, adding the frozen folds and pocket features."""
    arrays = load_inputs()
    spec = settings()["assets"]["receptor_analysis"]
    source = ROOT / spec["path"]
    c.require(c.sha(source) == spec["sha256"], "Receptor analysis inputs differ")
    with np.load(source, allow_pickle=False) as extra:
        c.require(str(extra["calibration_inputs_sha256"]) == sha256(DEFAULT_INPUT), "M2OR assay alignment differs")
        molecules = pd.DataFrame(arrays["m2or_x"], columns=arrays["properties"].tolist())
        molecules["mol_id"] = extra["molecule_ids"]
        molecules["fold"] = extra["folds"]
        molecules["split_group"] = extra["split_groups"]
        pockets = pd.DataFrame(extra["pocket_features"], columns=extra["pocket_names"].tolist())
        pockets["seq_id"] = extra["receptor_ids"]
    c.require(len(molecules) == 596 and len(pockets) == 1233 and pockets.shape[1] == 7,
              "Receptor analysis dimensions differ")
    c.require(np.isfinite(pockets.iloc[:, :6].to_numpy()).all(), "Invalid pocket descriptors")
    c.require(set(molecules.fold) == {1, 2, 3, 4, 5}
              and molecules.groupby("split_group").fold.nunique().max() == 1, "Frozen chemical-cluster folds differ")
    pairs = pd.DataFrame({"mi": arrays["mi"], "ri": arrays["ri"], "Responsive": arrays["y"]})
    return molecules, pockets, pairs


def _initialize(analysis, x, z, folds):
    global _WORKER
    _WORKER = analysis, x, z, folds


def _score_draw(task):
    rep, donors = task
    analysis, original_x, z, folds = _WORKER
    x = original_x if donors is None else original_x[donors]
    with threadpool_limits(limits=1):
        if analysis == "ranking":
            pooled, details, coefficients = evaluate(x, folds)
            return rep, pooled, details if rep == 0 else None
        ranks, details = [], []
        for fold, train, test, panel in folds:
            values, _ = fit_fold(x, z, train, test, panel, True, False)
            c.require(len(values) and np.isfinite(values).all(), "No finite held-out molecule-pair scores")
            ranks.append(values)
            details.append({"fold": fold, "molecule_pairs": len(values),
                            "crossed_responses": int(panel[2].sum()), "preference_reversal": float(values.mean())})
        pooled = {"preference_reversal": float(np.concatenate(ranks).mean())}
        return rep, pooled, details if rep == 0 else None


def run_analysis(analysis, permutations, workers, output):
    if permutations < 1 or workers < 1:
        raise ValueError("Permutations and workers must be positive")
    molecules, pockets, pairs = dataset()
    x, z = molecules.iloc[:, :7].to_numpy(), pockets.iloc[:, :6].to_numpy()
    split = molecule_splits(molecules, pairs)
    if analysis == "ranking":
        folds = [Fold(k, train, test, len(pockets)) for k, train, test in split]
    else:
        folds = [(k, train, test, panels(test)) for k, train, test in split]
    tasks = [(0, None)] + [(i + 1, donors) for i, donors in enumerate(molecule_draws(len(molecules), permutations))]
    rows, observed, observed_details = [], None, None
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize, initargs=(analysis, x, z, folds)) as pool:
        for rep, pooled, details in pool.map(_score_draw, tasks):
            if rep == 0:
                observed, observed_details = pooled, details
            else:
                rows.append({"permutation": rep, **pooled})
            if rep == 0 or rep % 10 == 0 or rep == permutations:
                print("{}: {}/{} permutations".format(analysis, rep, permutations), flush=True)
    summary = {"analysis": analysis, "molecules": len(molecules), "receptors": len(pockets),
               "measured_pairs": len(pairs), "folds": 5, "permutations": permutations,
               "molecule_permutation_seed": 11243, "observed": observed, "null": {},
               "per_fold": observed_details, "p_value_rule": "one-sided add-one: (1 + count(null >= observed))/(1 + permutations)",
               "calibration_inputs_sha256": sha256(DEFAULT_INPUT),
               "analysis_inputs_sha256": settings()["assets"]["receptor_analysis"]["sha256"]}
    for metric, value in observed.items():
        null = np.asarray([row[metric] for row in rows])
        ge = int((null >= value).sum())
        summary["null"][metric] = {"mean": float(null.mean()), "central95": np.quantile(null, [.025, .975]).tolist(),
                                    "ge_observed": ge, "upper_p": (1 + ge) / (1 + len(null))}
    if analysis == "ranking":
        summary["receptor_fold_panels"] = sum(len(fold.receptor_panels) for fold in folds)
    else:
        summary["molecule_pairs"] = sum(row["molecule_pairs"] for row in observed_details)
        summary["crossed_responses"] = sum(row["crossed_responses"] for row in observed_details)
        summary["pocket_features"] = "fixed_across_molecular_descriptor_permutations"
    c.write(output / "summary.json", summary)
    write_csv(output / "permutations.csv", rows)
    write_csv(output / "per_fold.csv", observed_details)
    return summary


def plot_results(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 3.5), squeeze=False)
    for ax, (name, summary) in zip(axes[0], results.items()):
        key = "within_receptor_auc_pairweighted" if name == "ranking" else "preference_reversal"
        table = pd.read_csv(output / name / "permutations.csv")
        ax.hist(table[key], bins=20, alpha=.6)
        ax.axvline(summary["observed"][key], color="red", label="Observed")
        ax.set(xlabel=name, ylabel="Permutations")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "receptor_response.svg")
    plt.close(fig)


def main(argv=None):
    defaults = settings()["receptor"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=("ranking", "preference", "all"), default="all")
    parser.add_argument("--ranking-permutations", type=int, default=defaults["ranking_permutations"])
    parser.add_argument("--preference-permutations", type=int, default=defaults["preference_permutations"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/receptor_response")
    args = parser.parse_args(argv)
    results = {}
    names = ("ranking", "preference") if args.analysis == "all" else (args.analysis,)
    for name in names:
        permutations = args.ranking_permutations if name == "ranking" else args.preference_permutations
        results[name] = run_analysis(name, permutations, args.workers, args.output / name)
    plot_results(results, args.output)
    print("Receptor-response results: " + str(args.output.resolve()))


if __name__ == "__main__":
    main()
