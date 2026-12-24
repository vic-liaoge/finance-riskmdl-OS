"""Tie-aware binary validation. Keep internal reference bins on the local host."""
from bisect import bisect_left
from collections import Counter, defaultdict
from math import ceil, exp, fsum, isfinite, log, log2, nextafter
from random import Random
import re


MIN_SIZE, MIN_SIDE = 30, 10
_EPS = 1e-15


def _valid(y, prob):
    if len(y) != len(prob) or not len(y):
        raise ValueError("标签和概率必须等长且非空")
    if any(label not in (0, 1) for label in y):
        raise ValueError("存在未映射为 0 或 1 的标签")
    if any(not isinstance(p, (int, float)) or isinstance(p, bool) or not 0 <= p <= 1
           for p in prob):
        raise ValueError("事件概率必须是 0 到 1 之间的有限数值")


def _enough(n, b):
    return n >= MIN_SIZE and min(b, n - b) >= MIN_SIDE


def _rank(y, prob):
    """O(n log n) exact ranking. Grouped ties also drive AP and capture."""
    n, b = len(y), sum(y)
    g = n - b
    m = dict(n=n, events=b, rate=b/n, mean_prob=fsum(prob)/n,
             brier=fsum((p - v)**2 for p, v in zip(prob, y))/n,
             logloss=-fsum(log(max(_EPS, p if v else 1-p)) for p, v in zip(prob, y))/n,
             auc=None, ap=None, ks=None, ks_threshold=None, ks_sign=None,
             lift5=None, lift10=None, recall5=None, recall10=None,
             top5_share=None, top10_share=None)
    if not b or not g:
        return m, []
    order = sorted(range(n), key=prob.__getitem__, reverse=True)
    wins2 = captured = previous = negatives = 0
    ap = 0.0
    best = -1
    for i, idx in enumerate(order, 1):
        captured += y[idx]
        p = prob[idx]
        if i != n and prob[order[i]] == p:
            continue
        db, dg = captured - previous, i - captured - negatives
        # Every lower non-event counts as a win, every tied non-event half a win.
        wins2 += db * (2 * (g - negatives) - dg)
        ap += (db/b)*(captured/i)
        negatives, previous = i - captured, captured
        distance = captured * g - negatives * b
        if abs(distance) > best:
            best = abs(distance)
            m.update(ks=best/(b*g), ks_threshold=p,
                     ks_sign=(distance > 0) - (distance < 0))
        for k in (5, 10):
            if i*100 >= n*k and m["lift%d" % k] is None:
                m["lift%d" % k] = (captured/i)/(b/n)
                m["recall%d" % k] = captured/b
                m["top%d_share" % k] = i/n
    m.update(auc=wins2/(2*b*g), ap=min(ap, 1.0))
    return m, order


def metrics(y, prob):
    """Exact scalar metrics for local selection. Not an external disclosure."""
    _valid(y, prob)
    return _rank(y, prob)[0]


def psi(reference, current, eps=1e-6):
    """Same ordered support, smoothing after normalization."""
    if not len(reference) or len(reference) != len(current) or not 0 < eps < 1:
        raise ValueError("PSI 的分箱或平滑参数不一致")
    def shares(counts):
        total = sum(counts)
        if total <= 0 or not isfinite(total) or any(not isfinite(v) or v < 0 for v in counts):
            raise ValueError("PSI 计数无效")
        return [(v/total + eps)/(1 + eps*len(counts)) for v in counts]
    return fsum((c-r)*log(c/r) for c, r in zip(shares(current), shares(reference)))


def score_from_pd(p, base=600.0, odds=50.0, pdo=20.0):
    """For calibrated event probabilities only. Good/bad odds double per PDO."""
    if not 0 <= p <= 1 or min(odds, pdo) <= 0 or not all(map(isfinite, (base, odds, pdo))):
        raise ValueError("概率或评分参数无效")
    p = min(1 - _EPS, max(_EPS, p))
    return base + pdo * (log2(1-p) - log2(p) - log2(odds))


def _counts(prob, cuts):
    result = [0] * (len(cuts) + 1)
    for p in prob:
        result[bisect_left(cuts, p)] += 1
    return result


def _reference(prob):
    values = sorted(prob)
    cuts = sorted({values[(len(values)*q-1)//10] for q in range(1, 10)})
    if values[0] == values[-1]:
        # A degenerate train distribution must still detect movement on either side.
        cuts = [nextafter(values[0], -1), values[0]]
    return {"cuts": cuts, "counts": _counts(prob, cuts)}


def _validate_reference(ref):
    cuts, counts = ref["cuts"], ref["counts"]
    if (len(cuts)+1 != len(counts) or len(cuts) > 20 or
            cuts != sorted(set(cuts)) or any(not isfinite(v) for v in cuts)):
        raise ValueError("训练基准分箱不完整")
    psi(counts, counts)


def _support(y, groups, indices=None):
    if indices is None:
        indices = range(len(y))
    if groups is None:
        return _enough(len(indices), sum(y[i] for i in indices))
    # Exclusive customer classes: any event makes this an event customer.
    classes = {}
    for i in indices:
        key = groups[i]
        if key is None or key == "":
            return False
        classes[key] = y[i] or classes.get(key, 0)
    return _enough(len(classes), sum(classes.values()))


def _protect_top(m, order, y, groups):
    """Only expose top-group rates if their complements and differences are safe."""
    end = len(y)
    for k in (10, 5):
        share = m["top%d_share" % k]
        if share is None:
            continue
        split = round(share*len(y))
        if (_support(y, groups, order[:split]) and
                (split == end or _support(y, groups, order[split:end]))):
            end = split
        else:
            for field in ("top%d_share", "lift%d", "recall%d"):
                m[field % k] = None


def _band_rows(y, prob, ordered, groups, buckets=10, cuts=None):
    """Merge adjacent risk bands until every group has sufficient support.

    Derive the low-resolution curve from the same groups. No row values.
    """
    if not ordered:
        return [], []
    n, b = len(y), sum(y)
    boundaries, start, next_quantile = [0], 0, 1
    if cuts:
        numeric=sorted(set(float(x) for x in cuts), reverse=True)
        if any(not isfinite(x) or not 0 <= x <= 1 for x in numeric) or len(numeric)>50:
            raise ValueError("风险分段切点无效")
        # Probability thresholds are applied to descending scores. Never split an equal-score tie.
        raw=[0]
        for cut in numeric:
            idx=next((i for i in range(raw[-1], n) if prob[ordered[i]] <= cut), n)
            if idx>raw[-1] and (idx==n or prob[ordered[idx-1]] != prob[ordered[idx]]):
                raw.append(idx)
        if raw[-1] < n:
            raw.append(n)
        boundaries=[0]
        for edge in raw[1:]:
            if edge==n or _support(y,groups,ordered[boundaries[-1]:edge]):
                boundaries.append(edge)
    else:
        buckets=max(2,min(50,int(buckets)))
        for i, idx in enumerate(ordered, 1):
            if i*buckets < n*next_quantile: continue
            if i < n and prob[idx] == prob[ordered[i]]: continue
            if _support(y, groups, ordered[start:i]): boundaries.append(i);start=i
            next_quantile = i*buckets//n + 1
    if len(boundaries) < 2:
        return [], []
    if boundaries[-1] < n:
        # Recheck the merged tail because a group may gain its first event there.
        boundaries[-1] = n
        while len(boundaries) >= 2 and not _support(y, groups, ordered[boundaries[-2]:]):
            boundaries.pop(-2)
    if len(boundaries) < 2:
        return [], []
    rows = []
    curve = [dict(fpr=0.0, tpr=0.0, precision=1.0, share=0.0)]
    cumulative = 0
    for j, (lo, hi) in enumerate(zip(boundaries, boundaries[1:]), 1):
        ids = ordered[lo:hi]
        count, events = hi - lo, sum(y[i] for i in ids)
        cumulative += events
        rows.append(dict(band=j, n=count, events=events, rate=events/count,
                         mean_prob=fsum(prob[i] for i in ids)/count,
                         min_prob=min(prob[i] for i in ids), max_prob=max(prob[i] for i in ids),
                         share=count/n, lift=(events/count)/(b/n), recall=events/b,
                         cumulative_recall=cumulative/b, cum_n=hi, cum_events=cumulative,
                         cum_goods=hi-cumulative))
        curve.append(dict(fpr=(hi-cumulative)/(n-b), tpr=cumulative/b,
                          precision=cumulative/hi, share=hi/n))
    return rows, curve


def _axis_max(value):
    if value is None or value <= 0 or not isfinite(value):
        return .05
    power=10**int(log(value,10)//1)
    scaled=value/power
    nice=1 if scaled<=1 else 2 if scaled<=2 else 2.5 if scaled<=2.5 else 5 if scaled<=5 else 10
    return nice*power


def _ks_evidence(rows, exact_ks, requested_groups, grouping):
    """One grouped KS contract for the page, report and API.

    Groups are ordered from highest predicted risk to lowest. Cumulative bad and
    good shares, counts, KS, Lift and capture therefore all share the same
    denominator and direction. This is the grouping/metric logic of the input
    r_eva.KS_score adapted to the local support and tie rules.
    """
    if not rows:
        return dict(rows=[], curve=[], ks=None, peak_band=None, exact_ks=exact_ks,
                    grouping=grouping, requested_groups=requested_groups, group_count=0,
                    direction="predicted_probability_descending_high_risk_first",
                    tie_policy="相同概率不拆段；低支持相邻段合并", axis_max=.05,
                    denominators=None)
    n=sum(r["n"] for r in rows); events=sum(r["events"] for r in rows); goods=n-events
    output=[]; curve=[dict(share=0.0, ks=0.0, cum_event_share=0.0, cum_good_share=0.0)]
    cum_n=cum_events=cum_goods=0; peak=0.0; peak_band=None; peak_signed=0.0
    for row in rows:
        cum_n+=row["n"]; cum_events+=row["events"]; cum_goods+=row["n"]-row["events"]
        bad_share=cum_events/events if events else None
        good_share=cum_goods/goods if goods else None
        signed=(bad_share-good_share) if bad_share is not None and good_share is not None else None
        out=dict(row)
        out.update(goods=row["n"]-row["events"], event_share=bad_share, good_share=good_share,
                   ks=signed, ks_abs=abs(signed) if signed is not None else None,
                   lower=row["min_prob"], upper=row["max_prob"], event_rate=row["rate"],
                   cum_events=cum_events, cum_goods=cum_goods, cum_n=cum_n,
                   cum_event_share=bad_share, cum_good_share=good_share,
                   cum_capture_rate=bad_share,
                   cumulative_lift=(bad_share/row["share"]) if bad_share is not None and row["share"] else None)
        output.append(out)
        share=cum_n/n
        curve.append(dict(share=share, ks=signed, cum_event_share=bad_share,
                          cum_good_share=good_share))
        if signed is not None and abs(signed)>peak:
            peak=abs(signed); peak_band=row["band"]; peak_signed=signed
    return dict(rows=output, curve=curve, ks=peak if peak_band is not None else None,
                ks_signed=peak_signed if peak_band is not None else None, peak_band=peak_band,
                exact_ks=exact_ks, grouping=grouping, requested_groups=requested_groups,
                group_count=len(output),
                direction="predicted_probability_descending_high_risk_first",
                tie_policy="相同概率不拆段；低支持相邻段合并", axis_max=_axis_max(peak),
                denominators=dict(n=n, events=events, goods=goods))


def _threshold(y, prob, threshold, groups):
    chosen = [i for i, p in enumerate(prob) if p >= threshold]
    result = dict(threshold=threshold, suppressed=True, share=None, precision=None,
                  recall=None, lift=None)
    if not _support(y, groups, chosen):
        return result
    if not _support(y, groups, [i for i, p in enumerate(prob) if p < threshold]):
        return result
    b = sum(y[i] for i in chosen)
    return dict(threshold=threshold, suppressed=False, share=len(chosen)/len(y),
                precision=b/len(chosen), recall=b/sum(y),
                lift=(b/len(chosen))/(sum(y)/len(y)))


def _calibration(y, prob):
    """Unpenalized diagnostic logistic intercept/slope, never a scoring transform."""
    unavailable = dict(slope=None, intercept=None)
    if not _enough(len(y), sum(y)) or min(prob) == max(prob):
        return unavailable
    logits = [log(max(_EPS,p)) - log(max(_EPS,1-p)) for p in prob]
    rate = sum(y)/len(y)
    a, b = log(rate/(1-rate)), 0.0
    for _ in range(35):
        g0 = g1 = h00 = h10 = h11 = 0.
        for v, x in zip(y, logits):
            z = max(-36.0, min(36.0, a+b*x))
            u = 1/(1+exp(-z))
            w = u*(1-u)
            g0 += v-u
            g1 += (v-u)*x
            h00 += w
            h10 += w*x
            h11 += w*x*x
        det = h00*h11 - h10*h10
        if det <= 1e-12 * max(1, h00*h11):
            return unavailable
        da = (h11*g0-h10*g1)/det
        db = (h00*g1-h10*g0)/det
        scale = max(1., abs(da)/5, abs(db)/5)
        a += da/scale
        b += db/scale
        if not isfinite(a+b) or max(abs(a),abs(b)) > 100:
            return unavailable
        if max(abs(da), abs(db)) < 1e-7:
            return dict(slope=b, intercept=a)
    return unavailable


def _event_interval(y, groups, reps=400, seed=42):
    """Cluster bootstrap via a multinomial draw over (size, events) counts.

    Identical clusters are exchangeable for the event rate. Sequential binomial
    draws are equivalent to sampling all units with replacement, even for
    unequal-size clusters. This interval is for incidence, not AUC or KS.
    """
    if groups is None:
        b = sum(y)
        hist = {(1, 0):len(y)-b, (1, 1):b}
    else:
        counts = {}
        for key, event in zip(groups, y):
            n, b = counts.get(key, (0, 0))
            counts[key] = (n+1, b+event)
        hist = Counter(counts.values())
    rng = Random(seed)
    units = sum(hist.values())
    draws, single_class = [], 0
    levels = sorted(hist.items())
    if not hasattr(rng, 'binomialvariate'):
        return None
    for _ in range(reps):
        left = available = units
        den = num = 0
        for (size, events), count in levels:
            take = left if count == available else rng.binomialvariate(left, count/available)
            left -= take
            available -= count
            den += size*take
            num += events*take
        single_class += int(num == 0 or num == den)
        draws.append(num/den)
    draws.sort()
    return dict(level=.95, low=draws[ceil(.025*reps)-1], high=draws[ceil(.975*reps)-1],
                unit="customer" if groups is not None else "row", seed=seed, reps=reps,
                single_class=single_class)


def _monthly(y, prob, months, groups, reference):
    if months is None or len(months) == 0:
        return []
    if len(months) != len(y):
        raise ValueError("月份和标签长度不一致")
    by_month = defaultdict(list)
    for i, month in enumerate(months):
        match = re.fullmatch(r"([12]\d{3})-?(0[1-9]|1[0-2])", str(month), flags=re.ASCII)
        if not match:
            raise ValueError("月份格式应为 YYYYMM 或 YYYY-MM")
        by_month["".join(match.groups())].append(i)
    hidden = {month for month, ids in by_month.items() if not _support(y, groups, ids)}
    if len(hidden) == 1 and len(by_month)>1:
        hidden.add(min((m for m in by_month if m not in hidden), key=lambda m:len(by_month[m])))
    rows = []
    for month, ids in sorted(by_month.items()):
        row = dict(month=month, suppressed=month in hidden, n=None, events=None,
                   rate=None, auc=None, ks=None, ap=None, psi=None, lift10=None)
        if month not in hidden:
            ps = [prob[i] for i in ids]
            ys = bytearray(y[i] for i in ids)
            detail, ordered = _rank(ys, ps)
            _protect_top(detail, ordered, ys, [groups[i] for i in ids] if groups is not None else None)
            row.update({k:detail[k] for k in ("n","events","rate","auc","ks","ap","lift10")})
            row["psi"] = psi(reference["counts"], _counts(ps, reference["cuts"]))
        rows.append(row)
    return rows


def evaluate(y, prob, months=None, reference=None, threshold=.5, groups=None, band_count=10, band_cuts=None):
    """Local evidence. Call on train once then reuse its reference on other sets.

    Holdout gates are enforced by the calling service. The reference object is
    for internal reuse only. Do not send it, group IDs or cell counts to MCP.
    """
    _valid(y, prob)
    if groups is not None and len(groups) != len(y):
        raise ValueError("客户分组和标签长度不一致")
    if not isinstance(threshold, (float, int)) or isinstance(threshold,bool) or not 0 <= threshold <= 1:
        raise ValueError("风险阈值必须在 0 至 1 之间")
    ref = _reference(prob) if reference is None else reference
    _validate_reference(ref)
    ref = {"cuts": list(ref["cuts"]), "counts": list(ref["counts"])}
    m, order = _rank(y, prob)
    sufficient = _support(y, groups)
    warnings = []
    if m["auc"] is None:
        warnings.append("当前分区只有一个类别，AUC、KS、AP 和 Lift 不可计算。")
    elif m["auc"] < .5:
        warnings.append("AUC 低于 0.5，核对事件方向、数据变动与特征编码。保留原始方向。")
    if not sufficient:
        warnings.append("事件或对照支持不足，整体标量仅供本机探索，分组与外部解读受限。")
    if groups is None:
        warnings.append("未提供客户键，无法核验客户级独立性，禁止发布对外统计。")
    if m["ks_sign"] == -1:
        warnings.append("KS 峰值处非事件的累计占比更高，需复核排序方向。")
    if not sufficient:
        m["ks_threshold"] = None
    _protect_top(m, order if sufficient else [], y, groups)
    bands, curve = _band_rows(y, prob, order, groups, band_count, band_cuts) if sufficient else ([], [])
    monthly = _monthly(y, prob, months, groups, ref) if sufficient else []
    if any(row["suppressed"] for row in monthly):
        warnings.append("月度存在低支持单元，已同时处理可倒推的小组。")
    calibration = _calibration(y, prob) if sufficient else {"slope":None,"intercept":None}
    if calibration["slope"] is None:
        warnings.append("校准斜率和截距不可识别或未收敛，请检查样本与分数分布。")
    strategy = _threshold(y, prob, threshold, groups)
    if not sufficient or strategy["suppressed"]:
        strategy = dict(threshold=threshold, suppressed=True, share=None, precision=None,
                        recall=None, lift=None)
        warnings.append("阈值任一侧支持不足，已隐藏阈值分组统计。")
    stability = psi(ref["counts"], _counts(prob, ref["cuts"])) if sufficient else None
    ks_evidence=_ks_evidence(bands,m["ks"],band_count,
                             "probability_cut" if band_cuts else "equal_frequency_rank")
    return dict(metrics=m, reference=ref, psi=stability, threshold=strategy, curve=curve,
                bands=bands, monthly=monthly, calibration=calibration, warnings=warnings,
                ks=ks_evidence, ks_table=ks_evidence["rows"], band_count=band_count,
                band_cuts=band_cuts,
                rate_interval=_event_interval(y, groups) if sufficient else None,
                publishable=bool(groups is not None and sufficient))
