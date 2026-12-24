"""Structured, snapshot-only evidence for the local review report.

The projection never refits or reads source rows.  It assembles the same
rule, screening, validation and explanation objects used by the live workflow
so a reviewer can trace how the displayed result was produced.
"""
from copy import deepcopy


def _evaluation(result):
    if not result:
        return None
    keys = ("metrics", "psi", "threshold", "calibration", "monthly", "warnings",
            "ks", "band_count", "band_cuts", "publishable", "rate_interval")
    return {k: deepcopy(result[k]) for k in keys if k in result}


def _version_summary(version):
    analysis = version.get("analysis") or {}
    return dict(
        version_id=version.get("id"), number=version.get("number"),
        parent_id=version.get("parent_id"), kind=version.get("kind"),
        created_at=version.get("created_at"), reason=version.get("reason") or "",
        rules=deepcopy(version.get("rules") or {}), digest=version.get("digest"),
        iv=analysis.get("iv"), missing_rate=analysis.get("missing_rate"),
        method=analysis.get("method"), bin_count=len(analysis.get("bins") or []),
        recommendation=analysis.get("recommendation"), usable=analysis.get("usable"),
        warnings=deepcopy(analysis.get("warnings") or []),
    )


def _adjustments(state):
    output = []
    active = state.get("active_rule_versions") or {}
    for name in state.get("features_order") or list(active):
        versions = (state.get("feature_versions") or {}).get(name) or []
        history = []
        previous = None
        for version in versions:
            item = _version_summary(version)
            if previous is not None:
                item["delta"] = dict(
                    iv=(item["iv"] - previous["iv"])
                    if item["iv"] is not None and previous["iv"] is not None else None,
                    missing_rate=(item["missing_rate"] - previous["missing_rate"])
                    if item["missing_rate"] is not None and previous["missing_rate"] is not None else None,
                    bins=item["bin_count"] - previous["bin_count"],
                )
            history.append(item)
            previous = item
        output.append(dict(feature=name, active_version_id=active.get(name),
                           adjustments=sum(item["kind"] == "adjust" for item in history),
                           history=history))
    return output


def _shap(state):
    raw = state.get("shap") or {}
    if not raw:
        return {"available": False, "limitations": ["尚未计算通过加和校验的 SHAP 结果。"]}
    return dict(
        available=True, method=raw.get("method"), part=raw.get("part"),
        scale=raw.get("scale"), n=raw.get("n"), events=raw.get("events"),
        population=raw.get("population"), seed=raw.get("seed"),
        stratified=raw.get("stratified"), base_value=raw.get("base_value"),
        max_error=raw.get("max_error"), importance=deepcopy(raw.get("importance") or []),
        limitations=["贡献值只描述当前模型行为，不等同于因果关系；抽样解释不改变验证分母。"],
    )


def build_evidence(state, report_id=None, revision=None, expires=None):
    training = state.get("training") or {}
    rules = training.get("rule_set") or None
    limits = []
    if not state.get("test"):
        limits.append("尚无测试集评估，不能把开发验证表现当作最终独立验证。")
    if not state.get("shap"):
        limits.append("没有通过加和校验的 SHAP 结果，解释章节仅保留证据缺口。")
    if not state.get("strict") or state.get("exploratory") or (state.get("holdout") or {}).get("exposed"):
        limits.append("存在探索性使用记录，不能据此主张独立盲测。")
    business = state.get("business") or {}
    if not all(str(business.get(k) or "").strip() for k in ("purpose", "label", "window", "limits")):
        limits.append("用途、标签、窗口或限制说明尚不完整。")
    screening = training.get("screening")
    if screening:
        limits.extend(screening.get("warnings") or [])
        for step in screening.get("steps") or []:
            if step.get("status") in ("unavailable", "skipped", "budget_stopped"):
                limits.append(f"{step.get('title') or step.get('id')}：{step.get('status')}；{step.get('reason') or '见筛选证据'}。")
    if not limits:
        limits.append("仍需人工复核适用客群、特征可得性、上线条件和监控阈值。")

    trials = []
    for trial in training.get("trials") or []:
        item = deepcopy(trial)
        item.setdefault("status", "ok")
        trials.append(item)

    return dict(
        schema_version=1,
        report=dict(id=report_id, revision=revision, expires=expires),
        lineage=dict(
            source_digest=state.get("source_digest"), pipeline_digest=state.get("pipeline_digest"),
            model_digest=state.get("model_digest"), rule_set=deepcopy(rules),
            holdout=deepcopy(state.get("holdout") or {}),
        ),
        adjustments=_adjustments(state),
        screening=deepcopy(screening),
        training=dict(
            algo=training.get("algo"), backend=training.get("backend"),
            params=deepcopy(training.get("params") or {}), method=training.get("method"),
            space=deepcopy(training.get("space") or {}), seed=training.get("seed"),
            objective=training.get("objective"), threshold=training.get("threshold"),
            converged=training.get("converged"), winner=training.get("winner"),
            candidate_features=deepcopy(training.get("candidate_features") or []),
            selected_features=deepcopy(state.get("selected") or []),
            selection_method=training.get("selection_method"),
            screening_trace=deepcopy(training.get("screening_trace") or []),
            rule_set=deepcopy(rules), trials=trials,
        ),
        validation=dict(train=_evaluation(training.get("train")),
                        validation=_evaluation(training.get("validation")),
                        test=_evaluation(state.get("test"))),
        shap=_shap(state),
        limits=list(dict.fromkeys(limits)),
    )
