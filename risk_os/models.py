"""Local binary learners. No dataset path, holdout input or model upload API."""
from __future__ import annotations

import base64
import importlib
import itertools
import math
import os
import random
from array import array
from bisect import bisect_left
from copy import deepcopy
from functools import lru_cache


def _spec(label, default, lo, hi, *space):
    return dict(label=label, type="int" if type(default) is int else "float",
                default=default, min=lo, max=hi, space=list(space))


_DEPTH = _spec("最大深度", 4, 1, 8, 2, 4, 6)
_LEAF = _spec("最小叶样本占比", 0.01, 0.0001, 0.5, 0.005, 0.01, 0.05)
_RATE = _spec("学习率", 0.05, 0.001, 1, 0.02, 0.05, 0.1)
_ROUNDS = _spec("迭代树数", 300, 1, 600, 100, 300, 500)
_COLS = _spec("列采样率", 0.8, 0.1, 1, 0.6, 0.8, 1.0)
_ALGORITHMS = {
    "lr": ("逻辑回归", dict(
        C=_spec("正则强度倒数 C", 1.0, 0.0001, 1e4, 0.1, 1.0, 10.0),
        max_iter=_spec("最大迭代次数", 1000, 1, 2000, 100, 500, 1000))),
    "tree": ("决策树", dict(max_depth=_DEPTH, min_samples_leaf=_LEAF)),
    "gbdt": ("GBDT", dict(
        n_estimators=_spec("迭代树数", 100, 1, 300, 50, 100, 200),
        max_depth=_spec("最大深度", 3, 1, 6, 2, 3, 4),
        learning_rate=_RATE,
        subsample=_spec("行采样率", 1.0, 0.1, 1, 0.7, 0.9, 1.0),
        min_samples_leaf=_LEAF)),
    "xgb": ("XGBoost", dict(
        n_estimators=_ROUNDS, max_depth=_DEPTH, learning_rate=_RATE,
        subsample=_spec("行采样率", 0.8, 0.1, 1, 0.7, 0.8, 1.0),
        colsample_bytree=_COLS,
        min_child_weight=_spec("最小子节点权重", 1.0, 0, 1000, 1.0, 10.0, 30.0),
        reg_lambda=_spec("L2 正则", 1.0, 0, 1000, 0.1, 1.0, 30.0))),
    "lgb": ("LightGBM", dict(
        n_estimators=_ROUNDS,
        max_depth=_spec("最大深度", 5, 1, 10, 3, 5, 7),
        num_leaves=_spec("最大叶数", 15, 2, 255, 7, 15, 31),
        learning_rate=_RATE,
        min_child_samples=_spec("最小叶样本数", 100, 1, 100000, 50, 100, 500),
        colsample_bytree={**_COLS, "default": 1.0})),
}
_MODULES = {"xgb": "xgboost", "lgb": "lightgbm"}
_NATIVE = {"lr": "L2 · L-BFGS", "tree": "CART · Gini", "gbdt": "Logistic GBDT"}
_sumprod = getattr(math, "sumprod", lambda a, b: sum(x*y for x, y in zip(a, b, strict=True)))


@lru_cache(maxsize=3)
def _available(module):
    try:
        importlib.import_module(module)
        return True
    except Exception:
        # Missing OpenMP and incompatible binary wheels also make a backend unusable.
        return False


def tpe_available():
    return _available("optuna")


def catalog():
    result = {}
    for algo, (label, spec) in _ALGORITHMS.items():
        module = _MODULES.get(algo)
        ok = module is None or _available(module)
        reason = "" if ok else f"{module} 未安装或无法加载，请检查扩展依赖和 OpenMP 运行库"
        result[algo] = dict(label=label, available=ok, reason=reason, params=deepcopy(spec))
    return result


def _integer(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} 需为 {lo} 至 {hi} 的整数")
    return value


def _value(spec, value):
    if (type(value) not in (int, float) or not spec["min"] <= value <= spec["max"]
            or (spec["type"] == "int" and type(value) is not int)):
        raise ValueError(f"{spec['label']} 需为 {spec['min']} 至 {spec['max']} 的"
                         + ("整数" if spec["type"] == "int" else "数值"))
    return value if spec["type"] == "int" else float(value)


def _valid(p):
    return "num_leaves" not in p or p["num_leaves"] <= 2 ** p["max_depth"]


def _params(algo, params):
    if not isinstance(algo, str) or algo not in _ALGORITHMS:
        raise ValueError("不支持的算法")
    spec = _ALGORITHMS[algo][1]
    if not isinstance(params, dict) or params.keys() - spec.keys():
        raise ValueError("算法参数包含未知字段")
    result = {k: _value(s, params.get(k, s["default"])) for k, s in spec.items()}
    if not _valid(result):
        raise ValueError("叶数不得超过 2 的最大深度次方")
    return result


def _space(algo, params, space):
    base = _params(algo, params)
    spec = _ALGORITHMS[algo][1]
    if not isinstance(space, dict) or space.keys() - spec.keys():
        raise ValueError("搜索字段不属于当前算法")
    axes = {}
    for key in spec:
        if key not in space:
            continue
        options = space[key]
        if not isinstance(options, list) or not 1 <= len(options) <= 64:
            raise ValueError("每个搜索字段须包含 1 到 64 个候选值")
        axes[key] = list(dict.fromkeys(_value(spec[key], v) for v in options))
    if math.prod(map(len, axes.values())) > 100000:
        raise ValueError("候选组合超过 100000，请缩减搜索空间")
    return base, axes


def candidates(algo, params, method, space, budget, seed=42):
    """Preview a finite, validated search. No fitting and no validation labels here."""
    _integer(seed, 0, 2**32-1, "随机种子")
    _integer(budget, 1, 50, "试验预算")
    base, axes = _space(algo, params, space)
    if method == "fixed" and not axes:
        return [base]
    if method not in ("grid", "random") or not axes:
        raise ValueError("固定参数须留空搜索空间，网格或随机搜索须指定候选值")
    rng = random.Random(seed)
    results = []
    valid = 0
    for row in itertools.product(*axes.values()):
        p = {**base, **dict(zip(axes, row))}
        if not _valid(p):
            continue
        valid += 1
        if valid <= budget:
            results.append(p)
            if method == "grid" and valid == budget:
                break
        else:
            # Reservoir sampling keeps memory bounded even for a wide random grid.
            at = rng.randrange(valid)
            if at < budget:
                results[at] = p
    if not results:
        raise ValueError("搜索空间没有满足条件的参数组合")
    if method == "random":
        rng.shuffle(results)
    return results


def tpe_candidate(algo, params, space, history, seed=42):
    """Return one untried point. History contains (parameters, validation utility)."""
    _integer(seed, 0, 2**32-1, "随机种子")
    base, axes = _space(algo, params, space)
    if not axes:
        raise ValueError("TPE 需要离散候选空间")
    if not tpe_available():
        raise ValueError("TPE 需要安装 Optuna")
    import optuna
    distributions = {k: optuna.distributions.CategoricalDistribution(v) for k, v in axes.items()}
    sampler = optuna.samplers.TPESampler(seed=(seed + len(history)) % (2**32),
                                         n_startup_trials=3)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    tried = set()
    for previous, score in history:
        previous = _params(algo, previous)
        if not math.isfinite(score) or any(previous[k] != base[k] for k in base.keys()-axes.keys()):
            raise ValueError("历史记录与当前搜索任务不符")
        values = {k: previous[k] for k in axes}
        study.add_trial(optuna.trial.create_trial(params=values, distributions=distributions,
                                                  value=score))
        tried.add(tuple(values.values()))
    for _ in range(8):
        trial = study.ask(fixed_distributions=distributions)
        vals = tuple(trial.params[k] for k in axes)
        p = {**base, **trial.params}
        if vals not in tried and _valid(p):
            return p
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    # TPE may prefer previously sampled points near the end of a finite grid.
    for vals in itertools.product(*axes.values()):
        p = {**base, **dict(zip(axes, vals))}
        if vals not in tried and _valid(p):
            return p
    raise ValueError("搜索空间已穷尽")


def _tick(progress, fraction, message):
    if progress is not None:
        progress(fraction, message)


def _columns(X, features=None):
    if (not isinstance(X, dict) or not X
            or any(not isinstance(name, str) or not name for name in X)):
        raise ValueError("需要非空、带列名的特征矩阵")
    if features is None:
        features = list(X)
    if X.keys() != set(features) or len(X) != len(features):
        raise ValueError("输入列与冻结的入模特征不一致")
    cols = [X[k] for k in features]
    n = len(cols[0])
    if not n or any(len(col) != n for col in cols):
        raise ValueError("样本为空或各列长度不同")
    if any(not all(map(math.isfinite, col)) for col in cols):
        raise ValueError("特征应先处理缺失及无穷值")
    return cols, n


def _labels(y, n, *, training=False):
    if len(y) != n or any(v not in (0, 1) for v in y):
        raise ValueError("标签必须与样本等长且只包含 0、1")
    if training and not 0 < sum(y) < n:
        raise ValueError("训练集需要同时包含两个类别")


def _sigmoid(v):
    z = math.exp(-abs(v))
    return 1/(1+z) if v >= 0 else z/(1+z)


def _linear(cols, weights, bias):
    out = [bias]*len(cols[0])
    for col, weight in zip(cols, weights, strict=True):
        if weight:
            out = [a + weight*b for a, b in zip(out, col)]
    return out


def _new_direction(gradient, memory):
    """L-BFGS two-loop recursion for the regularized logistic objective."""
    q = list(gradient)
    alphas = []
    for s, y, rho in reversed(memory):
        alpha = rho*_sumprod(s, q)
        q = [a - alpha*b for a,b in zip(q,y)]
        alphas.append(alpha)
    if memory:
        s, y, _ = memory[-1]
        scale = _sumprod(s,y) / _sumprod(y,y)
        q = [a*scale for a in q]
    for (s, y, rho), alpha in zip(memory, reversed(alphas)):
        d = alpha - rho*_sumprod(y,q)
        q = [a + d*b for a,b in zip(q,s)]
    return [-a for a in q]


def _fit_lr(cols, y, params, progress):
    """Train on centered unit-variance columns. Fold scaler into raw coefficients."""
    n = len(y)
    penalty = 1/(params["C"]*n)
    limit = params["max_iter"]
    means, scales, normalized = [], [], []
    for col in cols:
        mean = math.fsum(col) / n
        centered = array('d', (x-mean for x in col))
        scale = math.sqrt(_sumprod(centered, centered)/n) or 1.0
        if not math.isfinite(scale):
            raise ValueError("变量量级过大，请先缩放或盖帽")
        normalized.append(array('d', (z/scale for z in centered)))
        means.append(mean)
        scales.append(scale)
    _tick(progress, 0.03, "训练段标准化完成")

    def evaluate(w):
        scores = _linear(normalized, w[1:], w[0])
        # log(1 + exp(z)) - y*z, written to avoid overflow.
        value = sum(math.log1p(math.exp(-abs(z))) + (max(-z,0) if label else max(z,0))
                    for z,label in zip(scores,y))/n
        value += 0.5*penalty*_sumprod(w[1:],w[1:])
        return value, scores

    def gradient(w, scores):
        residual = [_sigmoid(z) - label for z,label in zip(scores,y)]
        return [sum(residual)/n] + [
            _sumprod(col,residual)/n + penalty*a for col,a in zip(normalized,w[1:])
        ]

    b = sum(y)
    w = [math.log(b/(n-b))] + [0.0]*len(cols)
    loss, scores = evaluate(w)
    g = gradient(w,scores)
    memory, converged = [], False
    completed = 0
    for iteration in range(limit):
        if max(map(abs,g)) <= 1e-7:
            converged = True
            break
        _tick(progress, 0.04 + 0.93*(iteration/(iteration+15)), f"逻辑回归 · 第 {iteration+1} 次迭代")
        direction = _new_direction(g,memory)
        slope = _sumprod(g,direction)
        if slope >= 0:
            direction = [-v for v in g]
            slope = -_sumprod(g,g)
            memory.clear()
        step = 1.0
        for _ in range(25):
            proposed = [a+step*d for a,d in zip(w,direction)]
            new_loss, scores = evaluate(proposed)
            if math.isfinite(new_loss) and new_loss <= loss + 1e-4*step*slope:
                break
            step *= 0.5
        else:
            break
        new_g = gradient(proposed,scores)
        s = [a-b for a,b in zip(proposed,w)]
        change = [a-b for a,b in zip(new_g,g)]
        sy = _sumprod(s,change)
        if sy > 1e-18:
            memory.append((s,change,1/sy))
            memory = memory[-10:]
        w, g, loss = proposed, new_g, new_loss
        completed = iteration+1
    converged = converged or max(map(abs,g)) <= 1e-7
    coef = [a/s for a,s in zip(w[1:], scales)]
    intercept = w[0]-_sumprod(coef,means)
    if not math.isfinite(intercept) or not all(map(math.isfinite,coef)):
        raise ValueError("拟合结果无法以当前特征量级稳定表示，请先缩放")
    return dict(coef=coef, intercept=intercept, means=means, iterations=completed,
                converged=converged, objective=loss, scaled_l2=True)


def _quantize(columns, rng, progress):
    """Use all unique thresholds for low cardinality, else sample training quantiles."""
    n = len(columns[0])
    sample = rng.sample(range(n), 8192) if n > 8192 else range(n)
    codes, thresholds = [], []
    for f, col in enumerate(columns):
        _tick(progress, 0.02+0.1*f/len(columns), "生成训练段直方图")
        low_cardinality = set()
        for x in col:
            low_cardinality.add(x)
            if len(low_cardinality)>64:
                break
        if len(low_cardinality)<=64:
            cuts = sorted(low_cardinality)[:-1]
        else:
            values = sorted(col[i] for i in sample)
            cuts = sorted({values[(len(values)*k-1)//64] for k in range(1,64)}
                          | {min(col),values[-1]})
        thresholds.append(cuts)
        codes.append(bytearray(bisect_left(cuts,x) for x in col))
    return codes, thresholds


def _histogram(codes, indices, response, size):
    counts, totals = [0]*size, [0.0]*size
    for i in indices:
        j = codes[i]
        counts[j] += 1
        totals[j] += response[i]
    return counts, totals


@lru_cache(maxsize=1)
def _compiled_histogram():
    """Explicit opt-in only. Build the bundled kernel in a private temp directory.

    No path or code originates in a dataset or model configuration. Never load
    a persistent shared object from the user's working directory.
    """
    import ctypes as ct
    from pathlib import Path
    import subprocess
    import sys
    import tempfile

    darwin = sys.platform == "darwin"
    compiler = "/usr/bin/clang" if darwin else "/usr/bin/cc"
    mode = "-dynamiclib" if darwin else "-shared"
    source = Path(__file__).resolve().with_name("models_histogram.c")
    if os.name != "posix":
        raise ValueError("直方图加速仅支持 macOS 或 Linux，请关闭 RISK_OS_ACCELERATE")
    try:
        with tempfile.TemporaryDirectory(prefix="risk_os_build_") as tmp:
            output = Path(tmp) / ("kernel.dylib" if darwin else "kernel.so")
            subprocess.run([compiler, "-O3", "-fPIC", "-ffp-contract=off", mode,
                            str(source), "-o", str(output)], cwd=tmp,
                           env={"PATH": "/usr/bin:/bin", "TMPDIR": tmp},
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=True, timeout=30)
            fn = ct.CDLL(str(output)).risk_os_histogram
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("无法编译直方图内核，请检查系统 C 编译器或关闭 RISK_OS_ACCELERATE") from exc

    fn.argtypes = [ct.POINTER(ct.c_ubyte), ct.POINTER(ct.c_double), ct.c_ulonglong,
                   ct.POINTER(ct.c_uint), ct.c_ulonglong, ct.POINTER(ct.c_uint),
                   ct.POINTER(ct.c_double), ct.c_uint]
    fn.restype = ct.c_int

    def accelerate(codes, indices, response, size):
        n = len(codes)
        if (len(response) != n or len(indices) > 2**32-1 or not 0 < size <= 256
                or not isinstance(codes,bytearray) or indices.typecode != "I"
                or response.typecode != "d"):
            raise ValueError("无效的直方图输入")
        counts = (ct.c_uint*size)()
        totals = (ct.c_double*size)()
        status = fn((ct.c_ubyte*n).from_buffer(codes),
                    (ct.c_double*n).from_buffer(response), n,
                    (ct.c_uint*len(indices)).from_buffer(indices), len(indices),
                    counts, totals, size)
        if status:
            raise ValueError("直方图索引越界")
        return counts, totals

    return accelerate


def _grow(codes, cuts, indices, response, hessian, leaf_min, depth, rate, histogram):
    """CART least-squares splits. Binary targets give the same ordering as Gini.

    Boosted trees fit negative gradients and perform one binomial Newton step
    per terminal region. Each branch retains training support for path SHAP.
    """
    size = len(indices)
    total = sum(response[i] for i in indices)
    best_gain = 1e-14
    winner = None
    if size >= 2*leaf_min and depth and (hessian is not None or 0 < total < size):
        for j, edges in enumerate(cuts):
            if not edges:
                continue
            counts, totals = histogram(codes[j],indices,response,len(edges)+1)
            left = 0
            aligned = 0.0
            for k in range(len(edges)):
                left += counts[k]
                aligned += totals[k]
                if not counts[k] or left < leaf_min:
                    continue
                right = size-left
                if right < leaf_min:
                    break
                gain = (aligned - total*left/size)**2 * size/(left*right)
                if gain > best_gain:
                    best_gain = gain
                    winner = j,k,left
    if winner is None:
        if hessian is None:
            return total/size
        mass = sum(hessian[i] for i in indices)
        return rate*max(-5.0,min(5.0,total/max(mass,1e-12)))
    j,k,nleft = winner
    lhs, rhs = array("I"), array("I")
    bins = codes[j]
    for i in indices:
        (lhs if bins[i]<=k else rhs).append(i)
    args = (response, hessian, leaf_min, depth-1, rate, histogram)
    return [j,cuts[j][k],nleft/size,_grow(codes,cuts,lhs,*args),_grow(codes,cuts,rhs,*args)]


def _leaf(tree, row):
    while isinstance(tree, list):
        tree = tree[3] if row[tree[0]] <= tree[1] else tree[4]
    return tree


def _add_tree(scores, tree, cols):
    for i in range(len(scores)):
        node = tree
        while isinstance(node, list):
            node = node[3] if cols[node[0]][i] <= node[1] else node[4]
        scores[i] += node


def _fit_trees(algo, cols, y, p, seed, progress):
    rng = random.Random(seed)
    codes, cuts = _quantize(cols, rng, progress)
    n = len(y)
    indices = array('I',range(n))
    total = p.get("n_estimators",1)
    nfit = min(n, max(2,round(n*p.get("subsample",1))))
    leaf_min = math.ceil(n*p["min_samples_leaf"])
    native = os.getenv("RISK_OS_ACCELERATE") == "1"
    histogram = _compiled_histogram() if native else _histogram
    if algo=="tree":
        response = array("d",iter(y)) if native else y
        tree = _grow(codes,cuts,indices,response,None,leaf_min,p["max_depth"],1,histogram)
        return dict(trees=[tree],intercept=0.0,iterations=1)
    b = sum(y)
    initial = math.log(b/(n-b))
    scores = [initial]*n
    trees = []
    for iteration in range(total):
        _tick(progress,0.12+0.86*iteration/total,f"GBDT · 第 {iteration+1}/{total} 棵树")
        train = indices if nfit==n else array("I",rng.sample(range(n),nfit))
        probs = [_sigmoid(x) for x in scores]
        residual = array("d",(t-pred for t,pred in zip(y,probs)))
        curvature = array("d",(pred*(1-pred) for pred in probs))
        tree = _grow(codes,cuts,train,residual,curvature,leaf_min,p["max_depth"],
                     p["learning_rate"],histogram)
        _add_tree(scores,tree,cols)
        trees.append(tree)
    return dict(trees=trees,intercept=initial,iterations=len(trees))


def _fit_external(algo, cols, y, params, seed, progress):
    mod = importlib.import_module(_MODULES[algo])
    import numpy as np
    matrix = np.column_stack(cols)
    target = np.asarray(y, dtype=np.int32)
    p = params.copy()
    rounds = p.pop("n_estimators")
    if algo == "xgb":
        class Monitor(mod.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                _tick(progress,0.05+0.93*(epoch+1)/rounds,f"XGBoost · 第 {epoch+1}/{rounds} 轮")
                return False
        data = mod.DMatrix(matrix,label=target,nthread=4)
        p.update(objective="binary:logistic", tree_method="hist", nthread=4,
                 verbosity=0, seed=seed)
        booster = mod.train(p,data,num_boost_round=rounds,callbacks=[Monitor()])
        blob = base64.b64encode(booster.save_raw(raw_format="ubj")).decode("ascii")
        iterations = booster.num_boosted_rounds()
    else:
        def update(env):
            i = env.iteration+1
            _tick(progress,0.05+0.93*i/rounds,f"LightGBM · 第 {i}/{rounds} 轮")
        data = mod.Dataset(matrix,label=target,params={"num_threads":4})
        p.update(objective="binary", deterministic=True, force_col_wise=True,
                 num_threads=4, verbosity=-1, seed=seed % (2**31))
        booster = mod.train(p,data,num_boost_round=rounds,callbacks=[update])
        blob = booster.model_to_string()
        iterations = booster.current_iteration()
    return dict(payload=blob, iterations=iterations, library_version=mod.__version__)


def _external(model, cols, contributions=False):
    import numpy as np
    matrix = np.column_stack(cols)
    if model["algo"] == "xgb":
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(bytearray(base64.b64decode(model["payload"], validate=True)))
        booster.set_param({"nthread":4})
        matrix = xgb.DMatrix(matrix,nthread=4)
        if contributions:
            return booster.predict(matrix,pred_contribs=True), booster.predict(matrix,output_margin=True)
        return booster.predict(matrix)
    import lightgbm as lgb
    booster = lgb.Booster(model_str=model["payload"])
    if contributions:
        return (booster.predict(matrix,pred_contrib=True,num_threads=4),
                booster.predict(matrix,raw_score=True,num_threads=4))
    return booster.predict(matrix,num_threads=4)


def fit(algo, X, y, params, seed=42, progress=None):
    p = _params(algo,params)
    _integer(seed,0,2**32-1,"随机种子")
    if algo in _MODULES and not _available(_MODULES[algo]):
        raise ValueError(catalog()[algo]["reason"])
    _tick(progress,0.0,"校验训练矩阵")
    cols, n = _columns(X)
    _labels(y,n,training=True)
    if algo == "lr":
        fitted = _fit_lr(cols,y,p,progress)
    elif algo in ("tree","gbdt"):
        fitted = _fit_trees(algo,cols,y,p,seed,progress)
    else:
        fitted = _fit_external(algo,cols,y,p,seed,progress)
    result = dict(algo=algo,features=list(X),params=p,seed=seed,
                  backend=_NATIVE.get(algo,_MODULES.get(algo)),converged=True,format_version=1)
    result.update(fitted)
    _tick(progress,1.0,"拟合完成")
    return result


def predict(model, X):
    """Event probabilities on all rows. Never infer direction from evaluation labels."""
    cols,n = _columns(X,model["features"])
    algo = model["algo"]
    if algo in _MODULES:
        probs = _external(model,cols).tolist()
    else:
        if algo=="lr":
            scores = _linear(cols,model["coef"],model["intercept"])
        elif algo in ("tree","gbdt"):
            scores = [model["intercept"]]*n
            for tree in model["trees"]:
                _add_tree(scores,tree,cols)
        else:
            raise ValueError("模型算法不匹配")
        probs = scores if algo=="tree" else [_sigmoid(s) for s in scores]
    if len(probs)!=n or any(not 0 <= p <= 1 for p in probs):
        raise ValueError("预测概率无效")
    return probs


def _paths(node, rules, output):
    """Each leaf contributes a product over unique features, even with repeated splits."""
    if not isinstance(node,list):
        if node:
            output.append((node,tuple((j,*entry) for j,entry in rules.items()),{}))
        return
    j, cut, left, yes, no = node
    lo,hi,prob = rules.get(j,(-math.inf,math.inf,1.0))
    _paths(yes,{**rules,j:(lo,min(hi,cut),prob*left)},output)
    _paths(no,{**rules,j:(max(lo,cut),hi,prob*(1-left))},output)


def _path_effects(value, rules, mask):
    """Integrate the multilinear extension of the path game exactly.

    Unknown features follow training branch cover and known features follow x.
    For a leaf, the partial of its multilinear extension with respect to player j
    is value * (match_j - p_j) * product_{i != j}(p_i + t*(match_i-p_i)).
    Integration from 0 to 1 gives that player's Shapley allocation.
    """
    parts = [(p, ((mask >> k)&1) - p) for k,(*_,p) in enumerate(rules)]
    effects = []
    for j, (_,delta) in enumerate(parts):
        poly = [value*delta]
        for i,(a,b) in enumerate(parts):
            if i==j:
                continue
            nxt = [0.0]*(len(poly)+1)
            for power,v in enumerate(poly):
                nxt[power] += v*a
                nxt[power+1] += v*b
            poly = nxt
        effects.append(math.fsum(v/(k+1) for k,v in enumerate(poly)))
    return effects


def _local_shap(model):
    if model["algo"]=="lr":
        coef = model["coef"]
        means = model["means"]
        baseline = model["intercept"]+_sumprod(coef,means)

        def explain_linear(row):
            return ([b*(x-m) for x,b,m in zip(row,coef,means)],
                    model["intercept"]+_sumprod(row,coef))

        return "Linear SHAP · 训练均值",baseline,explain_linear
    paths = []
    for tree in model["trees"]:
        _paths(tree,{},paths)
    baseline = model["intercept"] + math.fsum(
        value*math.prod(rule[3] for rule in rules) for value,rules,_ in paths)

    def explain_tree(row):
        shap = [0.0]*len(row)
        for value,rules,cache in paths:
            mask = 0
            for k,(j,lo,hi,_) in enumerate(rules):
                if lo < row[j] <= hi:
                    mask |= 1 << k
            if mask not in cache:
                cache[mask] = _path_effects(value,rules,mask)
            for rule,delta in zip(rules,cache[mask]):
                shap[rule[0]] += delta
        target = model["intercept"]+math.fsum(_leaf(t,row) for t in model["trees"])
        return shap,target

    return "Tree SHAP · 训练路径分布",baseline,explain_tree


def _sample(y, limit, seed, stratified):
    """Return (row index, population weight) with optional event enrichment."""
    rng = random.Random(seed)
    n = len(y)
    count = min(n,limit)
    if count == n:
        return [(i,1/n) for i in range(n)]
    events = sum(y)
    if not stratified or events in (0,n):
        return [(i,1/count) for i in rng.sample(range(n),count)]
    if count<2:
        raise ValueError("分层抽样量至少为 2")
    event_count = max(count-(n-events), min(events,count//2))
    samples = []
    for label, size, nlabel in [(1,event_count,events),(0,count-event_count,n-events)]:
        pool = [i for i,t in enumerate(y) if t==label]
        samples.extend((i,nlabel/(n*size)) for i in rng.sample(pool,size))
    return samples


def explain(model,X,y,limit=1000,seed=42,stratified=False,progress=None):
    """Return aggregate Shapley values only. Never report an individual prediction."""
    _integer(limit,1,2**31-1,"解释抽样量")
    _integer(seed,0,2**32-1,"随机种子")
    if type(stratified) is not bool:
        raise ValueError("分层开关必须为布尔值")
    _tick(progress,0.0,"正在选择解释样本")
    names = model["features"]
    cols,n = _columns(X,names)
    _labels(y,n)
    selected = _sample(y,limit,seed,stratified)
    algo = model["algo"]
    if algo in _MODULES:
        method = _MODULES[algo]+" · 原生 Tree SHAP"
        baseline = None
    else:
        method,baseline,explain_one = _local_shap(model)
    signed = [0.0]*len(names)
    absolute = [0.0]*len(names)
    max_error = 0.0
    point_rows=[]
    for start in range(0,len(selected),128):
        _tick(progress,start/len(selected),f"校验 SHAP 加和 · {start}/{len(selected)}")
        block = selected[start:start+128]
        if algo in _MODULES:
            sliced = [[col[i] for i,_ in block] for col in cols]
            contrib,raw_outputs = _external(model,sliced,contributions=True)
            if baseline is None:
                baseline = float(contrib[0][-1])
        for k,(i,weight) in enumerate(block):
            if algo in _MODULES:
                phi = contrib[k][:-1].tolist()
                target = float(raw_outputs[k])
                if abs(float(contrib[k][-1])-baseline)>1e-5:
                    raise ValueError("解释基准值不一致")
            else:
                phi,target = explain_one([col[i] for col in cols])
            error = abs(baseline+math.fsum(phi)-target)
            if not math.isfinite(error) or error > 1e-5 or len(phi)!=len(names):
                raise ValueError("SHAP 加和未通过，停止输出解释")
            max_error = max(max_error,error)
            for j,v in enumerate(phi):
                signed[j] += v*weight
                absolute[j] += abs(v)*weight
            if len(point_rows)<200:
                point_rows.append({"row":i,"values":[round(float(v),8) for v in phi],"prediction":round(float(target),8),"event":int(y[i])})
    importance = [dict(feature=name,value=absolute[j],mean=signed[j]) for j,name in enumerate(names)]
    importance.sort(key=lambda d:-d["value"])
    _tick(progress,1.0,"SHAP 加和校验完成")
    top_names=[x["feature"] for x in importance[:10]]
    top_index=[names.index(x) for x in top_names]
    global_charts={
        "importance":[{"feature":x["feature"],"value":x["value"]} for x in importance],
        "beeswarm":[{"feature":names[j],"points":[r["values"][j] for r in point_rows]} for j in top_index],
        "cross":[{"feature":names[j],"mean":sum(r["values"][j] for r in point_rows)/max(1,len(point_rows))} for j in top_index],
        "heatmap":{"features":top_names,"rows":[r["values"] for r in point_rows[:50]]},
        "dependence":[{"feature":names[j],"x":list(range(min(50,len(point_rows)))),"y":[r["values"][j] for r in point_rows[:50]]} for j in top_index[:5]],
    }
    local=[]
    for r in point_rows[:5]:
        pairs=sorted(zip(names,r["values"]),key=lambda x:-abs(x[1]))[:10]
        local.append({"row":r["row"],"prediction":r["prediction"],"event":r["event"],"waterfall":pairs,"force":pairs})
    return dict(method=method,scale="probability" if algo=="tree" else "logit",
                n=len(selected),events=sum(y[i] for i,_ in selected),population=n,
                seed=seed,stratified=stratified,base_value=baseline,max_error=max_error,
                importance=importance,global_charts=global_charts,local=local)
