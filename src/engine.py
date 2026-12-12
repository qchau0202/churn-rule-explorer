"""Rule mining and selection: FP-Growth, productivity and stability filters,
greedy coverage with a marginal precision floor (PSG-M), and baselines.
Code follows the project notebook; globals are replaced by an explicit Config."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class Config:
    L: float = 2.0          # precision floor = L x base churn rate
    K: int = 10             # rule budget
    minsup: float = 0.03
    maxlen: int = 3
    alpha: float = 0.05
    B: int = 100            # bootstrap resamples
    stab: float = 0.8
    seed: int = 42


METHODS = ["PSG-M", "PSG-B", "G-M", "PSG", "G", "Weighted covering",
           "Jaccard filter", "Top-K lift", "Tree leaves"]
DESCRIPTION = {
    "PSG-M": "Productive, stable rules, greedy coverage, marginal precision floor (main method)",
    "PSG-B": "Same candidates, selected by expected net benefit (exploratory)",
    "G-M": "Greedy coverage with the marginal floor, no statistical filters",
    "PSG": "Productive, stable rules, greedy coverage, per-rule floor only",
    "G": "Greedy coverage only",
    "Weighted covering": "CN2-SD style weighted covering",
    "Jaccard filter": "Most precise rules with pairwise overlap below 0.5 (midterm method)",
    "Top-K lift": "The K most precise rules",
    "Tree leaves": "Leaves of a depth-3 decision tree that reach the floor",
}


# ---------------------------------------------------------------- items
class Itemizer:
    """Turns a data frame into boolean items; numeric columns are cut at quartiles."""
    def fit(s, X):
        s.spec = []
        for c in X.columns:
            if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 10:
                e = np.unique(np.quantile(X[c], [.25, .5, .75]))
                s.spec += [(c, "bin", e, i) for i in range(len(e) + 1)]
            else:
                s.spec += [(c, "cat", None, v) for v in sorted(X[c].astype(str).unique())]
        s.names = [f"{c}=Q{v+1}" if k == "bin" else f"{c}={v}" for c, k, e, v in s.spec]
        return s

    def transform(s, X):
        cache, cols = {}, []
        for c, k, e, v in s.spec:
            if (c, k) not in cache:
                cache[c, k] = np.searchsorted(e, X[c].values) if k == "bin" else X[c].astype(str).values
            cols.append(cache[c, k] == v)
        return np.column_stack(cols)


# ------------------------------------------------------------ FP-Growth
class _N:
    __slots__ = ("item", "count", "parent", "children")
    def __init__(s, item, parent): s.item = item; s.count = 0; s.parent = parent; s.children = {}
def _build(tx, minc):
    cnt = Counter()
    for items, c in tx:
        for i in items: cnt[i] += c
    freq = {i: c for i, c in cnt.items() if c >= minc}
    rank = {i: r for r, (i, _) in enumerate(sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])))}   # f-list order
    root = _N(None, None); header = defaultdict(list)
    for items, c in tx:
        node = root
        for i in sorted((i for i in items if i in freq), key=rank.__getitem__):
            ch = node.children.get(i)
            if ch is None: ch = _N(i, node); node.children[i] = ch; header[i].append(ch)
            ch.count += c; node = ch
    return header, freq
def _mine(header, freq, minc, suffix, out, maxlen):
    for item in sorted(freq, key=lambda i: (freq[i], i)):
        new = suffix + (item,); out[tuple(sorted(new))] = freq[item]
        if len(new) >= maxlen: continue
        cpb = []                                                          # conditional pattern base of `item`
        for node in header[item]:
            path = []; p = node.parent
            while p.item is not None: path.append(p.item); p = p.parent
            if path: cpb.append((path, node.count))
        if cpb:
            h2, f2 = _build(cpb, minc)
            if f2: _mine(h2, f2, minc, new, out, maxlen)
def fpgrowth_own(M, minsup, maxlen):
    minc = int(np.ceil(minsup * M.shape[0] - 1e-9)); tx = [(np.flatnonzero(r).tolist(), 1) for r in M]
    header, freq = _build(tx, minc); out = {}; _mine(header, freq, minc, (), out, maxlen); return out

# ------------------------------------------------------------ selection
def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def candidates(M, y, cfg):
    freq = fpgrowth_own(M, cfg.minsup, cfg.maxlen); tau = cfg.L * y.mean(); R, cov = [], []
    for s in sorted(freq):
        m = M[:, list(s)].all(1)
        if y[m].mean() >= tau:
            R.append(s); cov.append(m)
    return R, np.array(cov).reshape(len(R), len(y)), tau


def productive(M, y, R, cov, cfg):
    if not R:
        return np.zeros(0, bool)
    a, N, Kc, n, owner = [], [], [], [], []
    for j, s in enumerate(R):
        for i in s:
            parent = M[:, [q for q in s if q != i]].all(1) if len(s) > 1 else np.ones(len(y), bool)
            a.append(y[cov[j]].sum()); N.append(parent.sum()); Kc.append(y[parent].sum())
            n.append(cov[j].sum()); owner.append(j)
    p = stats.hypergeom.sf(np.array(a) - 1, N, Kc, n)
    worst = np.zeros(len(R)); np.maximum.at(worst, owner, p)
    return holm(worst) < cfg.alpha


def stable(y, cov, tau, cfg):
    if len(cov) == 0:
        return np.zeros(0, bool)
    n = len(y); W = np.random.default_rng(cfg.seed).multinomial(n, np.ones(n) / n, size=cfg.B).T.astype(np.float32)
    C = cov.astype(np.float32); tot = C @ W; tp = C @ (W * y[:, None].astype(np.float32))
    return ((tp >= tau * tot - 1e-6) & (tot > 0)).mean(1) >= cfg.stab


def greedy(cov, y, idx, k, floor=0.0):
    chosen, done, pos = [], np.zeros(len(y), bool), y == 1
    for _ in range(k):
        if not len(idx):
            break
        new = cov[idx] & ~done; gain = (new & pos).sum(1); fp_ = (new & ~pos).sum(1)
        ok = (gain > 0) & (gain >= floor * (gain + fp_) - 1e-9)
        if not ok.any():
            break
        b = np.lexsort((fp_, -gain, ~ok))[0]; chosen.append(idx[b]); done |= cov[idx[b]]
    return chosen


def greedy_benefit(cov, y, idx, k, R):
    chosen, done, pos = [], np.zeros(len(y), bool), y == 1
    for _ in range(k):
        if not len(idx):
            break
        new = cov[idx] & ~done; g = (new & pos).sum(1); h = (new & ~pos).sum(1); val = R * g - (g + h)
        b = int(np.argmax(val))
        if val[b] <= 0:
            break
        chosen.append(idx[b]); done |= cov[idx[b]]
    return chosen


def by_precision(cov, y):
    n = cov.sum(1); prec = (cov & (y == 1)).sum(1) / n
    return np.lexsort((-n, -prec))


def jaccard_filter(cov, y, k):
    sel = []
    for j in by_precision(cov, y):
        if all((cov[j] & cov[i]).sum() / (cov[j] | cov[i]).sum() < 0.5 for i in sel):
            sel.append(j)
        if len(sel) == k:
            break
    return sel


def weighted_cover(cov, y, k):
    times = np.zeros(len(y)); sel = []; C = cov.astype(float)
    for _ in range(min(k, len(cov))):
        w = np.where(y == 1, 1 / (1 + times), 1.0); W = w.sum(); cw = C @ w; pw = C @ (w * y)
        score = (cw / W) * (pw / cw - (w * y).sum() / W); score[sel] = -np.inf
        j = int(np.argmax(score)); sel.append(j); times += cov[j] & (y == 1)
    return sel


def tree_rules(Mtr, ytr, Mte, tau, cfg):
    tr = DecisionTreeClassifier(max_depth=cfg.maxlen, min_samples_leaf=int(np.ceil(cfg.minsup * len(ytr))),
                                random_state=cfg.seed).fit(Mtr, ytr)
    a, b = tr.apply(Mtr), tr.apply(Mte)
    leaves = sorted([l for l in np.unique(a) if ytr[a == l].mean() >= tau], key=lambda l: -ytr[a == l].sum())[:cfg.K]
    parent = {}
    for p, (l, r) in enumerate(zip(tr.tree_.children_left, tr.tree_.children_right)):
        if l >= 0:
            parent[l] = (p, tr.tree_.feature[p]); parent[r] = (p, tr.tree_.feature[p])
    sets = []
    for l in leaves:
        s, q = [], l
        while q in parent:
            q, f = parent[q]; s.append(int(f))
        sets.append(tuple(s))
    cte = np.array([b == l for l in leaves]).reshape(len(leaves), len(Mte))
    return sets, cte


def fit_all(Mtr, ytr, Mte, cfg):
    """Fit every method on the training items; return {method: (item sets, test coverage matrix)}."""
    k = cfg.K
    R, cov, tau = candidates(Mtr, ytr, cfg)
    P = productive(Mtr, ytr, R, cov, cfg); S = stable(ytr, cov, tau, cfg); every = np.arange(len(R))
    pick = {"Top-K lift": list(by_precision(cov, ytr)[:k]), "Jaccard filter": jaccard_filter(cov, ytr, k),
            "Weighted covering": weighted_cover(cov, ytr, k), "G": greedy(cov, ytr, every, k),
            "PSG": greedy(cov, ytr, every[P & S], k), "G-M": greedy(cov, ytr, every, k, tau),
            "PSG-M": greedy(cov, ytr, every[P & S], k, tau),
            "PSG-B": greedy_benefit(cov, ytr, every[P & S], k, 1 / tau)}
    out = {}
    for m, sel in pick.items():
        sets = [R[j] for j in sel]
        out[m] = (sets, np.array([Mte[:, list(s)].all(1) for s in sets]).reshape(len(sets), len(Mte)))
    out["Tree leaves"] = tree_rules(Mtr, ytr, Mte, tau, cfg)
    info = dict(candidates=len(R), productive=int(P.sum()), stable=int(S.sum()), both=int((P & S).sum()))
    return out, tau, info


def summarise(sets, cte, y, tau):
    u = cte.any(0) if len(sets) else np.zeros(len(y), bool)
    return dict(recall=float(y[u].sum() / y.sum()), precision=float(y[u].mean()) if u.sum() else float("nan"),
                flagged=float(u.mean()), rules=len(sets), floor_met=bool(u.sum() and y[u].mean() >= tau))


def rule_table(sets, cte, Mtr, ytr, y, names):
    """One row per rule, in selection order, with train/test precision and cumulative recall."""
    done = np.zeros(len(y), bool); rows = []
    for s, c in zip(sets, cte):
        tr = Mtr[:, list(s)].all(1); new = c & ~done; done |= c
        rows.append({"Rule": " AND ".join(names[i] for i in s),
                     "Train precision": ytr[tr].mean(), "Test precision": y[c].mean() if c.sum() else np.nan,
                     "Customers flagged": int(c.sum()), "New churners found": int(y[new].sum()),
                     "Cumulative recall": y[done].sum() / y.sum()})
    return pd.DataFrame(rows)


def run(X, y, cfg):
    """Hold-out evaluation used by the demo: stratified 80/20 split, everything fitted on the 80%."""
    a, b = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=cfg.seed)
    it = Itemizer().fit(X.iloc[a]); Ma, Mb = it.transform(X.iloc[a]), it.transform(X.iloc[b])
    out, tau, info = fit_all(Ma, y[a], Mb, cfg)
    yb = y[b]
    res = {m: dict(summarise(s, c, yb, tau), tables=rule_table(s, c, Ma, y[a], yb, it.names)) for m, (s, c) in out.items()}
    return dict(results=res, tau=tau, info=info, base=float(y.mean()), n_train=len(a), n_test=len(b),
                test_churners=int(yb.sum()))
