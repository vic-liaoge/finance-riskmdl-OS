"""Honest, reproducible feature screening for Plan B.

Only real procedures are exposed.  Unimplemented Boruta/Null Importance paths
are explicitly unavailable; no correlation ranking is relabelled as one of
those algorithms.  LR procedures fit on the training partition.  Tree SHAP
backward uses validation metrics for candidate diagnostics and records that
fact; the workflow never passes the test partition here.
"""
from bisect import bisect_left
import hashlib
import math

from . import evaluation, models

CONTRACT = "risk_os.screening/v1"
LR_PARAMS = {"C": 1e4, "max_iter": 80}
L1_ALPHA, L1_MAX_ITER = .02, 250
VIF_MAX, CORR_MAX, PSI_MAX, MIN_IV = 10.0, .7, .25, .02
STEPWISE_CANDIDATES, STEPWISE_ROUNDS, TREE_ROUNDS, TREE_SHAP_LIMIT = 30, 20, 8, 500


def catalog(algo):
    linear = algo == "lr"
    family = "linear" if linear else "tree" if algo in ("tree", "gbdt", "xgb", "lgb") else None
    if family is None:
        return {}
    available = models.catalog().get(algo, {}).get("available", False)
    result = {
        "none": dict(label="不自动筛选", available=True, reason=None, family=family,
                     implementation="none", input_transform="woe_v1"),
    }
    if linear:
        result.update(
            stepwise=dict(label="真实前向 Stepwise（训练段 BIC）", available=True, reason=None,
                          family=family, implementation="forward_stepwise_bic",
                          input_transform="woe_v1"),
            lasso=dict(label="真实 L1 逻辑回归 + Stepwise 精筛", available=True, reason=None,
                       family=family, implementation="l1_logistic_proximal_gradient+forward_stepwise_bic",
                       input_transform="woe_v1"),
        )
    else:
        result["shap_backward"] = dict(
            label="原生 SHAP 引导后向剔除", available=available,
            reason=None if available else f"算法 {algo} 的后端不可用",
            family=family, implementation="native_shap_backward", input_transform="woe_v1")
    result["boruta"] = dict(
        label="Boruta", available=False,
        reason="本轮未实现真实 Boruta（需要可选依赖），不提供代理替代。",
        family=family, implementation="unavailable", input_transform="woe_v1")
    return result


def _dig(names):
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()[:16]


def _step(step_id, title, implementation, partition, before, after, params=None,
          reasons=None, seed=None, status="executed"):
    return dict(id=step_id, title=title, status=status, implementation=implementation,
                partition=partition, seed=seed,
                input=dict(count=len(before), names=list(before), digest=_dig(before)),
                output=dict(count=len(after), names=list(after), digest=_dig(after)),
                params=dict(params or {}), reasons=list(reasons or []), warnings=[])


def _notify(progress, fraction, message):
    if progress is not None:
        progress(max(0, min(.99, float(fraction))), message)


def _check_matrix(algo, X, y, V, z, max_features):
    if algo not in ("lr", "tree", "gbdt", "xgb", "lgb") or not X:
        raise ValueError("筛选需要有效的算法与候选特征")
    if not isinstance(max_features, int) or isinstance(max_features, bool) or not 1 <= max_features <= len(X):
        raise ValueError("筛选后变量数必须在 1 到候选变量数之间")
    if V is None or set(V) != set(X) or not y or not z:
        raise ValueError("训练与验证输入不一致")
    for name in X:
        if len(X[name]) != len(y) or len(V[name]) != len(z):
            raise ValueError("特征矩阵与标签长度不一致")
        if name not in ("", None) and any(not math.isfinite(float(v)) for v in X[name]):
            raise ValueError("训练特征含非有限值")


def _is_constant(values):
    return not values or min(values) == max(values)


def _corr(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va <= 0 or vb <= 0:
        return 0.0
    return max(-1.0, min(1.0, sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)))


def _psi(train, valid, bins=10):
    if _is_constant(train):
        return 0.0
    ordered = sorted(train)
    cuts = []
    for k in range(1, bins):
        value = ordered[min(len(ordered) - 1, len(ordered) * k // bins)]
        if not cuts or value > cuts[-1]:
            cuts.append(value)
    def counts(values):
        out = [0] * (len(cuts) + 1)
        for value in values:
            out[bisect_left(cuts, value)] += 1
        return out
    return evaluation.psi(counts(train), counts(valid))


def _correlation_filter(names, X, ivs):
    kept = list(names)
    reasons = []
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            rho = _corr(X[names[i]], X[names[j]])
            if abs(rho) >= CORR_MAX:
                pairs.append((abs(rho), names[i], names[j], rho))
    for _, a, b, rho in sorted(pairs, reverse=True):
        if a not in kept or b not in kept:
            continue
        drop = b if (ivs.get(b, 0), b) < (ivs.get(a, 0), a) else a
        kept.remove(drop)
        reasons.append(dict(feature=drop, code="high_correlation", value=round(rho, 6),
                            detail=f"与 {a if drop == b else b} 的 WOE 相关绝对值达到阈值 {CORR_MAX}，保留 IV 更高者"))
    return kept, reasons


def _inverse(matrix):
    n = len(matrix)
    work = [list(row) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(work[r][col]))
        if abs(work[pivot][col]) < 1e-12:
            return None
        work[col], work[pivot] = work[pivot], work[col]
        p = work[col][col]
        work[col] = [v / p for v in work[col]]
        for row in range(n):
            if row == col:
                continue
            factor = work[row][col]
            if factor:
                work[row] = [a - factor * b for a, b in zip(work[row], work[col])]
    return [row[n:] for row in work]


def _vif_filter(names, X, ivs):
    kept = list(names)
    reasons = []
    while len(kept) > 1:
        corr = [[1.0 if i == j else _corr(X[a], X[b]) for j, b in enumerate(kept)]
                for i, a in enumerate(kept)]
        inverse = _inverse(corr)
        if inverse is None:
            worst = max(((abs(_corr(X[a], X[b])), a, b) for i, a in enumerate(kept)
                         for b in kept[i + 1:]), default=None)
            if worst is None:
                break
            _, a, b = worst
            drop = b if (ivs.get(b, 0), b) < (ivs.get(a, 0), a) else a
        else:
            vif = [inverse[i][i] for i in range(len(kept))]
            peak = max(vif)
            if peak <= VIF_MAX:
                break
            drop = kept[vif.index(peak)]
            reasons.append(dict(feature=drop, code="high_vif", value=round(peak, 4),
                                detail=f"迭代 VIF 超过阈值 {VIF_MAX}"))
            kept.remove(drop)
            continue
        reasons.append(dict(feature=drop, code="singular_after_correlation",
                            detail="相关矩阵奇异，按高相关低 IV 剔除"))
        kept.remove(drop)
    return kept, reasons


def _logloss(y, p):
    eps = 1e-12
    return -sum(math.log(max(eps, q if label else 1 - q)) for y_, q in zip(y, p) for label in (y_,)) / len(y)


def _fit(algo, names, X, y, params, seed):
    return models.fit(algo, {name: X[name] for name in names}, y, params, seed=seed)


def _bic(y, p, k):
    eps = 1e-12
    ll = sum(math.log(max(eps, q)) if label else math.log(max(eps, 1 - q)) for label, q in zip(y, p))
    return k * math.log(len(y)) - 2 * ll


def _stepwise(names, X, y, max_features, seed, ivs, progress):
    selected, remaining = [], list(names)
    mean_y = sum(y) / len(y)
    current = _bic(y, [mean_y] * len(y), 1)
    iterations, fit_count = [], 0
    while remaining and len(selected) < max_features and len(iterations) < STEPWISE_ROUNDS:
        best = None
        for name in remaining:
            model = _fit("lr", selected + [name], X, y, LR_PARAMS, seed)
            p = models.predict(model, {k: X[k] for k in selected + [name]})
            score = _bic(y, p, len(selected) + 2)
            fit_count += 1
            if best is None or (score, name) < (best[0], best[1]):
                best = (score, name)
        if best is None or best[0] + 1e-9 >= current:
            break
        _, chosen = best
        selected.append(chosen)
        remaining.remove(chosen)
        current = best[0]
        iterations.append(dict(round=len(selected), feature=chosen, bic=current,
                               input_count=len(selected), candidate_count=len(remaining) + 1))
        _notify(progress, .35 + .35 * len(iterations) / max(1, max_features),
                f"前向 Stepwise 第 {len(iterations)} 轮")
    return selected, iterations, fit_count


def _l1_logistic(names, X, y, alpha=L1_ALPHA, max_iter=L1_MAX_ITER):
    n, p = len(y), len(names)
    if not p:
        return [], []
    means, scales, cols = [], [], []
    for name in names:
        mean = sum(X[name]) / n
        centered = [v - mean for v in X[name]]
        scale = math.sqrt(sum(v * v for v in centered) / n) or 1.0
        means.append(mean); scales.append(scale)
        cols.append([v / scale for v in centered])
    rate = min(1 - 1e-9, max(1e-9, sum(y) / n))
    bias = math.log(rate / (1 - rate))
    weights = [0.0] * p

    def loss(b, w):
        total = 0.0
        for i, label in enumerate(y):
            z = b + sum(w[j] * cols[j][i] for j in range(p) if w[j])
            total += math.log1p(math.exp(-abs(z))) + (max(-z, 0) if label else max(z, 0))
        return total / n + alpha * sum(abs(v) for v in w)

    current = loss(bias, weights)
    step = 1.0 / (max(1.0, .25 * p))
    iterations = 0
    for iterations in range(1, max_iter + 1):
        residual = []
        for i, label in enumerate(y):
            z = bias + sum(weights[j] * cols[j][i] for j in range(p) if weights[j])
            residual.append(1 / (1 + math.exp(-z)) - label)
        gb = sum(residual) / n
        gw = [sum(cols[j][i] * residual[i] for i in range(n)) / n for j in range(p)]
        accepted = False
        for _ in range(12):
            nb = bias - step * gb
            nw = []
            for j in range(p):
                value = weights[j] - step * gw[j]
                threshold = step * alpha
                nw.append(max(0.0, value - threshold) if value > threshold else
                          min(0.0, value + threshold) if value < -threshold else 0.0)
            candidate = loss(nb, nw)
            delta = (nb - bias) ** 2 + sum((a - b) ** 2 for a, b in zip(nw, weights))
            if candidate <= current - delta / (2 * step) + 1e-12:
                accepted = True
                break
            step *= .5
        if not accepted:
            break
        change = max([abs(nb - bias)] + [abs(a - b) for a, b in zip(nw, weights)])
        bias, weights, current = nb, nw, candidate
        if change < 1e-5:
            break
    return [name for name, weight in zip(names, weights) if abs(weight) > 1e-9], weights


def _linear_run(method, names, X, y, V, z, max_features, ivs, seed, progress):
    before = list(names)
    kept = [n for n in names if not _is_constant(X[n])]
    reasons = [dict(feature=n, code="single_value", detail="训练 WOE 为单一值")
               for n in names if n not in kept]
    kept = [n for n in kept if ivs.get(n, 1.0) >= MIN_IV]
    reasons += [dict(feature=n, code="low_iv", value=ivs.get(n), detail=f"训练 IV 低于 {MIN_IV}")
                for n in names if n in kept and ivs.get(n, 1.0) < MIN_IV]
    steps = [_step("filter", "可用性 / 单值与 IV 过滤", "train_iv_threshold", "train",
                   before, kept, {"min_iv": MIN_IV}, reasons)]
    if not kept:
        return kept, steps, [], {"stop_reason": "no_candidate_after_iv"}
    before, reasons = kept, []
    kept = [n for n in kept if _psi(X[n], V[n]) <= PSI_MAX]
    reasons = [dict(feature=n, code="high_psi", value=round(_psi(X[n], V[n]), 6),
                    detail=f"训练/验证 WOE PSI 超过 {PSI_MAX}") for n in kept]
    steps.append(_step("psi", "分布稳定性 PSI", "woe_distribution_psi", "validation",
                       before, kept, {"max_psi": PSI_MAX}, reasons))
    if not kept:
        return kept, steps, [], {"stop_reason": "no_candidate_after_psi"}
    before = kept
    kept, reasons = _correlation_filter(kept, X, ivs)
    steps.append(_step("correlation", "WOE 相关去冗余", "pearson_on_woe", "train",
                       before, kept, {"corr_max": CORR_MAX}, reasons))
    before = kept
    kept, reasons = _vif_filter(kept, X, ivs)
    steps.append(_step("vif", "VIF 迭代检查", "vif_iterative", "train",
                       before, kept, {"vif_max": VIF_MAX}, reasons))
    if not kept:
        return kept, steps, [], {"stop_reason": "no_candidate_after_vif"}
    pool = sorted(kept, key=lambda n: (-ivs.get(n, 0), n))[:STEPWISE_CANDIDATES]
    if method == "lasso":
        before = kept
        selected, weights = _l1_logistic(kept, X, y)
        steps.append(_step("lasso", "真实 L1 惩罚逻辑回归", "l1_logistic_proximal_gradient", "train",
                           before, selected, {"alpha": L1_ALPHA, "max_iter": L1_MAX_ITER}, [
                               dict(feature=n, code="l1_zero", detail="L1 系数为零")
                               for n in kept if n not in selected]))
        if not selected:
            return [], steps, [], {"stop_reason": "l1_removed_all"}
        kept = [n for n in kept if n in selected]
        pool = kept
    else:
        selected = []
    selected, iterations, fits = _stepwise(pool, X, y, max_features, seed, ivs, progress)
    steps.append(_step("stepwise", "前向 Stepwise（训练 BIC）", "forward_stepwise_bic", "train",
                       pool, selected, {"criterion": "BIC", "C": 1e4, "max_iter": 80,
                                        "candidate_pool_limit": STEPWISE_CANDIDATES},
                       [dict(round=x["round"], feature=x["feature"], bic=round(x["bic"], 6))
                        for x in iterations], seed=seed))
    stop = "max_features_reached" if len(selected) >= max_features else "bic_no_improvement"
    return selected, steps, iterations, {"stop_reason": stop, "fit_count": fits}


def _tree_run(algo, names, X, y, V, z, max_features, ivs, params, seed, objective, progress):
    before = list(names)
    kept = [n for n in names if not _is_constant(X[n])]
    steps = [_step("filter", "可用性与单值过滤", "single_value_filter", "train", before, kept, {},
                   [dict(feature=n, code="single_value") for n in names if n not in kept])]
    if not kept:
        return kept, steps, [], {"stop_reason": "no_candidate"}
    before = kept
    kept = [n for n in kept if _psi(X[n], V[n]) <= PSI_MAX]
    steps.append(_step("psi", "分布稳定性 PSI", "woe_distribution_psi", "validation",
                       before, kept, {"max_psi": PSI_MAX},
                       [dict(feature=n, code="high_psi", detail=f"PSI 超过 {PSI_MAX}") for n in before if n not in kept]))
    if not kept:
        return kept, steps, [], {"stop_reason": "no_candidate_after_psi"}
    before = kept
    kept, reasons = _correlation_filter(kept, X, ivs)
    steps.append(_step("correlation", "WOE 相关去冗余", "pearson_on_woe", "train",
                       before, kept, {"corr_max": CORR_MAX}, reasons))
    if not kept:
        return kept, steps, [], {"stop_reason": "no_candidate_after_correlation"}

    def fit_and_importance(subset, fraction, message):
        _notify(progress, fraction, message)
        model = _fit(algo, subset, X, y, params, seed)
        explained = models.explain(model, {k: X[k] for k in subset}, y,
                                   limit=min(TREE_SHAP_LIMIT, len(y)), seed=seed, stratified=True)
        cutoff = min(1.0, max(0.0, fraction))
        importance = sorted(explained["importance"], key=lambda x: (-x["value"], x["feature"]))
        _notify(progress, cutoff, message + " 完成")
        return model, explained, importance

    current = list(kept)
    last_importance = None
    rounds = 0
    while len(current) > max_features and rounds < TREE_ROUNDS:
        model, explained, importance = fit_and_importance(
            current, .45 + .3 * rounds / max(1, TREE_ROUNDS), f"SHAP 后向剔除第 {rounds+1} 轮")
        last_importance = importance
        weakest = importance[-1]["feature"]
        before = list(current)
        current.remove(weakest)
        rounds += 1
        steps.append(_step(f"shap_backward_{rounds}", "原生 SHAP 引导后向剔除",
                           "native_shap_backward", "train", before, current,
                           {"shap_n": explained["n"], "seed": seed, "scale": explained["scale"]},
                           [dict(feature=weakest, code="lowest_mean_abs_shap",
                                 value=importance[-1]["value"],
                                 detail="按本轮真实 SHAP 全局重要性剔除最低变量")], seed=seed))
    stop = "max_features_reached" if len(current) == max_features else "round_budget_exhausted"
    if len(current) > max_features:
        model, explained, importance = fit_and_importance(current, .8, "SHAP 预算截断")
        last_importance = importance
        best = [x["feature"] for x in importance[:max_features]]
        before = list(current)
        current = [n for n in current if n in best]
        steps.append(_step("shap_budget_trim", "SHAP 重要性截断至目标变量数", "native_shap_backward",
                           "train", before, current,
                           {"shap_n": explained["n"], "seed": seed, "max_features": max_features},
                           [dict(feature=n, code="below_top_max_features") for n in before if n not in current],
                           seed=seed, status="budget_stopped"))
    model, explained, importance = fit_and_importance(current, .9, "核对最终子集 SHAP")
    _notify(progress, .98, "计算候选子集验证表现")
    metric = evaluation.metrics(z, models.predict(model, {k: V[k] for k in current}))
    score = metric.get(objective)
    final_step = _step("shap_final", "最终子集原生 SHAP 核对", "native_shap_backward", "train",
                       current, current, {"shap_n": explained["n"], "seed": seed,
                                          "scale": explained["scale"], "objective": objective,
                                          "validation_score": score}, [], seed=seed)
    steps.append(final_step)
    trace = [dict(step=i + 1, feature=x["feature"], score=round(x["value"], 8),
                  reason="最终子集原生 SHAP 平均绝对贡献") for i, x in enumerate(importance)]
    return current, steps, trace, {"stop_reason": stop, "score": score,
                                   "rounds": rounds, "fit_count": rounds + 1}


def run(algo, X, y, V, z, method, max_features, feature_info=None, params=None,
        seed=42, objective="ap", progress=None):
    """Run one honest screening path and return selected, evidence, legacy trace."""
    _check_matrix(algo, X, y, V, z, max_features)
    if objective not in ("ap", "auc", "ks"):
        raise ValueError("筛选目标指标无效")
    available = catalog(algo)
    if method not in available:
        raise ValueError(f"该算法不支持筛选方法 {method}，可选：{', '.join(k for k,v in available.items() if v['available'])}")
    choice = available[method]
    names = list(X)
    if method == "none":
        evidence = dict(contract=CONTRACT, family=choice["family"], requested="none",
                        implementation="none", input=dict(partition="train", validation_used=False,
                        transform="woe_v1", features=names), params={}, steps=[],
                        result=dict(selected=names, stop_reason="not_requested"),
                        warnings=[])
        return names, evidence, []
    if not choice["available"]:
        raise ValueError(choice["reason"] or "筛选方法不可用")
    if method == "boruta":
        raise ValueError(choice["reason"])
    info = feature_info or {}
    ivs = {name: float((info.get(name) or {}).get("iv", 1.0)) for name in names}
    if algo == "lr":
        if method not in ("stepwise", "lasso"):
            raise ValueError("逻辑回归只接受 none、stepwise 或 lasso")
        selected, steps, extra, result = _linear_run(
            method, names, X, y, V, z, max_features, ivs, int(seed), progress)
        implementation = ("l1_logistic_proximal_gradient+forward_stepwise_bic"
                          if method == "lasso" else "forward_stepwise_bic")
        family = "linear"
        validation_used = any(step["partition"] == "validation" for step in steps)
    else:
        if method != "shap_backward":
            raise ValueError("树模型只接受 none 或 shap_backward；Boruta/Null Importance 本轮不可用")
        if not params:
            raise ValueError("树模型筛选需要完整的模型初始参数")
        selected, steps, extra, result = _tree_run(
            algo, names, X, y, V, z, max_features, ivs, params, int(seed), objective, progress)
        implementation = "native_shap_backward"
        family = "tree"
        validation_used = True
        extra = [x for x in extra] if isinstance(extra, list) else []
        warnings = ["树模型筛选在后向评估中使用开发验证集指标，验证集不再独立；不存在独立证据时可切换为不自动筛选。"]
    if not selected:
        raise ValueError("筛选后没有保留变量，请调整阈值或选择“不自动筛选”。")
    detail = []
    for name in names:
        item = dict(info.get(name) or {})
        item.update(name=name, iv=ivs.get(name))
        detail.append(item)
    evidence = dict(
        contract=CONTRACT, family=family, requested=method, implementation=implementation,
        input=dict(partition="train", validation_used=validation_used, transform="woe_v1",
                   features=names, features_detail=detail),
        params=dict(alpha=L1_ALPHA, l1_max_iter=L1_MAX_ITER, stepwise_c=1e4,
                    max_iter=LR_PARAMS["max_iter"], max_features=max_features,
                    min_iv=MIN_IV, max_psi=PSI_MAX, corr_max=CORR_MAX, vif_max=VIF_MAX,
                    tree_shap_limit=TREE_SHAP_LIMIT, tree_rounds=TREE_ROUNDS),
        steps=steps, result=dict(selected=list(selected), **result),
        warnings=[],
    )
    if not isinstance(extra, list):
        extra = []
    legacy = ([dict(step=i + 1, feature=n, score=round(ivs.get(n, 0), 8),
                    reason="真实前向 Stepwise 选入") for i, n in enumerate(selected)]
              if algo == "lr" else
              [dict(step=x["step"], feature=x["feature"], score=x["score"], reason=x["reason"])
               for x in extra])
    return list(selected), evidence, legacy
