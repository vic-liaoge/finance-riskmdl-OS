"""Local review sections and a deliberately small external disclosure protocol.

Only summary(state) can project run results out of the application. Show the
preview after local approval of the evidence scope before calling interpret.
Do not expose the network function as an MCP tool.
"""
from http.client import HTTPSConnection
import json
import math
import re


# Fixed hosts and paths. No user URLs, environment proxies, retries or redirects.
# Registry checked against each vendor's Chat Completions docs, 2026-12-23.
# https://developers.openai.com/api/docs/models/gpt-6-luna
# https://developers.openai.com/api/docs/models/gpt-5-mini
# https://api-docs.deepseek.com/api/create-chat-completion/
# https://platform.kimi.com/docs/api/chat
# https://docs.bigmodel.cn/api-reference/模型-api/对话补全
PROVIDERS = {
    "openai": ("api.openai.com", "/v1/chat/completions",
               ("gpt-6-luna", "gpt-5-mini")),
    "deepseek": ("api.deepseek.com", "/chat/completions",
                 ("deepseek-flash", "deepseek-v4-pro")),
    "kimi": ("api.moonshot.cn", "/v1/chat/completions",
             ("kimi-k3.1-pro", "kimi-k3")),
    "zhipu": ("open.bigmodel.cn", "/api/paas/v4/chat/completions",
              ("glm-4.7-flash", "glm-4.7", "glm-5.4")),
}
_ALGOS = {"lr": "逻辑回归", "tree": "决策树", "dt": "决策树", "gbdt": "GBDT",
          "xgb": "XGBoost", "xgboost": "XGBoost", "lgb": "LightGBM", "lgbm": "LightGBM",
          "lightgbm": "LightGBM", "logistic": "逻辑回归"}
_FIELDS = ("auc", "ks", "ap", "brier", "rate")
_LIMITED = "未达到客户级披露条件，仅可在本机查看获准的汇总。"
_TOPICS = {
    "direction": "核对事件定义和预测方向，禁止在评价时翻转分数。",
    "gap": "优先比较训练与开发验证差距，检查特征可得时点与过拟合。",
    "rare": "事件稀少，建议补充固定容量捕获率、AP 和分层解释。",
    "stability": "检查得分分布、渠道和时段是否发生变化，再解释模型表现。",
    "calibration": "请对照预测均值与实际事件率，核验概率校准和抽样机制。",
    "ranking": "将排序指标与同分段的实际覆盖比例、业务处置容量联合评估。",
}


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _support(package):
    m = package.get("metrics") or {}
    n, b = m.get("n"), m.get("events")
    return (package.get("publishable") is True and type(n) is int and type(b) is int
            and n >= 30 and min(b, n-b) >= 10
            and all(_finite(m.get(k)) and 0 <= m[k] <= 1 for k in _FIELDS))


def summary(state):
    """Fixed evidence for MCP and vendor preview. Never project holdout or names."""
    training = state.get("training") or {}
    valid = training.get("validation") or {}
    train = training.get("train") or {}
    if not all(_support(x) for x in (train, valid)):
        return {"status":"insufficient_support"}
    facts = {"status":"development_only"}
    for part, package in (("train",train), ("validation",valid)):
        # No row counts, extreme values, identifiers, custom columns or subgroup queries.
        facts[part] = {k:round(float(package["metrics"][k]), 3) for k in _FIELDS}
    return facts


def _check(summary):
    if type(summary) is not dict or summary.get("status") != "development_only":
        raise ValueError(_LIMITED)
    if set(summary) != {"status", "train", "validation"}:
        raise ValueError("外发摘要字段不符合约定")
    for part in (summary["train"], summary["validation"]):
        if (type(part) is not dict or set(part) != set(_FIELDS) or
            any(not _finite(v) or not 0 <= v <= 1 or v != round(v, 3)
                for v in part.values())):
            raise ValueError("外发摘要超出白名单")


def _topics(facts):
    t, v = facts["train"], facts["validation"]
    choices = []
    if v["auc"] < .5:
        choices.append("direction")
    if round(t["auc"] - v["auc"], 3) > .05 or round(t["ks"] - v["ks"], 3) > .10:
        choices.append("gap")
    if v["rate"] < .02:
        choices.append("rare")
    return choices + ["calibration", "stability", "ranking"]


def _provider(provider, model):
    if provider not in PROVIDERS:
        raise ValueError("请选择预设服务")
    host, path, options = PROVIDERS[provider]
    model = model or options[0]
    if model not in options:
        raise ValueError("请选择该服务已登记的模型")
    return host, path, model


def preview(provider, model, summary):
    """Exact body of the request. The caller previews host/path separately."""
    _check(summary)
    _, _, model = _provider(provider, model)
    request = {
        "evidence": summary,
        "review_topics": {k:_TOPICS[k] for k in _topics(summary)},
    }
    return {
        "model": model,
        "stream": False,
        **({"store": False} if provider == "openai" else {}),
        **({"max_completion_tokens": 2048} if provider in ("openai", "kimi")
           else {"max_tokens": 2048}),
        "messages": [
            {"role":"system","content":(
                "你是信贷模型评审助手。根据训练和开发验证的汇总指标，按复核优先级从 "
                'review_topics 选择两个不同的键。严格返回 {"topics":["键一","键二"]}。'
                "不要输出其他内容。不得作出授信或审批决定。")},
            {"role":"user","content":json.dumps(request, ensure_ascii=False, sort_keys=True,
                                                 allow_nan=False, separators=(",",":"))},
        ],
    }


def _post(host, path, api_key, body):
    if not isinstance(api_key, str) or not re.fullmatch(r"[!-~]{1,1024}", api_key):
        raise ValueError("服务凭据格式无效")
    connection = HTTPSConnection(host, 443, timeout=16)
    try:
        connection.request("POST", path, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                           {"Authorization": "Bearer " + api_key,
                            "Content-Type":"application/json", "Accept":"application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("服务暂不可用")
        payload = response.read(65537)
        if len(payload) > 65536:
            raise ValueError("响应过大")
        choice = json.loads(payload)["choices"][0]
        result = choice["message"]
        if (choice.get("finish_reason") != "stop" or result.get("role") != "assistant"
                or result.get("tool_calls") or result.get("function_call")):
            raise ValueError("响应未完成或包含工具调用")
        return json.loads(result["content"])
    finally:
        connection.close()


def _local(summary, reason, topics=None):
    v = summary["validation"]
    choices = topics or _topics(summary)[:2]
    return (f"{reason} 开发验证 AUC {v['auc']:.3f}，KS {v['ks']:.3f}，AP {v['ap']:.3f}。"
            + "".join(_TOPICS[key] for key in choices))


def interpret(provider, api_key, model, summary):
    """One explicit, user-approved request. Render evidence and text locally.

    The provider may only prioritize two existing review prompts. No model
    generated prose, metrics or instructions reach the UI, logs or report.
    """
    try:
        _check(summary)
    except (ValueError, TypeError, OverflowError):
        return _LIMITED
    if not api_key or provider in ("local", "rules", "", None):
        return _local(summary, "本地规则。")
    try:
        body = preview(provider, model, summary)
        host, path, _ = _provider(provider, model)
        response = _post(host, path, api_key, body)
        if type(response) is not dict or set(response) != {"topics"}:
            raise ValueError
        topics = response["topics"]
        if (type(topics) is not list or len(topics) != 2 or topics[0] == topics[1]
                or any(x not in _topics(summary) for x in topics)):
            raise ValueError
    except Exception:
        # Network, TLS and parsing failures may contain private data. Never echo them.
        return _local(summary, "服务不可用或响应未通过校验，已改用本地规则。")
    return _local(summary, "模型建议复核顺序，指标与表述由本地证据生成。", topics)


def _fmt(value, pct=False):
    if not _finite(value):
        return "不可计算"
    return format(value, ".2%" if pct else ".4f")


def _note(value, fallback="待补充"):
    """For reviewed local text only. The UI must also render it as text."""
    if not isinstance(value, str) or not value.strip():
        return fallback
    return " ".join(value.replace("<","＜").replace(">","＞").split())[:320]


def _metric_text(name, package):
    m = package.get("metrics") or {}
    if not m:
        return name + "暂无计算证据。"
    text = (f"{name}共 {m.get('n',0):,} 条，事件率 {_fmt(m.get('rate'),True)}，"
            f"AUC {_fmt(m.get('auc'))}，KS {_fmt(m.get('ks'))}，AP {_fmt(m.get('ap'))}，"
            f"Brier {_fmt(m.get('brier'))}，平均预测概率 {_fmt(m.get('mean_prob'),True)}。")
    if _finite(m.get("auc")) and m["auc"] < .5:
        text += "排序方向存在明显疑点，先核实事件映射。"
    if _finite(m.get("lift10")):
        text += (f"风险前 10% 在同分合并后覆盖 {_fmt(m.get('top10_share'),True)}，"
                 f"捕获 {_fmt(m.get('recall10'),True)} 的事件，Lift {_fmt(m['lift10'])}。")
    return text


def report(state):
    """Version snapshot, local-only narrative. No automatic approval or decision."""
    sections = []
    def section(title, body):
        sections.append(dict(title=title, body=body))

    business = state.get("business") or {}
    config = state.get("config") or {}
    frozen = state.get("summary") or {}
    profile = frozen.get("profile") or {}
    selected = set(state.get("selected") or [])
    features = state.get("features") or []
    training = state.get("training") or {}
    train = training.get("train") or {}
    valid = training.get("validation") or {}
    test = state.get("test") or {}
    shap = state.get("shap") or {}
    flags = []
    if state.get("synthetic"):
        flags.append("合成演练数据仅用于功能核验，不能推断真实业务表现")
    if not state.get("strict") or state.get("exploratory") or (state.get("holdout") or {}).get("exposed"):
        flags.append("存在探索性使用记录，不能据此主张独立盲测")
    if training.get("converged") is False:
        flags.append("优化过程未收敛，应调整参数并重新验证")
    if not all(_note(business.get(k), "") for k in ("purpose","label","window","limits")):
        flags.append("用途、标签、窗口或限制说明尚不完整")
    if not selected:
        flags.append("缺少冻结特征清单")
    if not _support(valid):
        flags.append("开发验证缺少客户级支持或有效区分度证据")
    if not test:
        flags.append("尚无测试评估")
    elif not _support(test):
        flags.append("测试集支持或证据不足")
    elif test["metrics"]["auc"] < .5:
        flags.append("测试排序方向待核验")
    usable_shap = (_finite(shap.get("max_error")) and 0 <= shap["max_error"] <= 1e-5
                   and bool(shap.get("importance")))
    if not usable_shap:
        flags.append("缺少通过加和校验的解释结果")
    if not train.get("reference") or not valid.get("reference") or (
            valid["reference"] != train["reference"] or
            test and test.get("reference") != train["reference"]):
        flags.append("训练基准缺失或版本不一致，暂不采用稳定性比较")
    text = "本页为评审草稿，不直接作出授信、上线或审批决定。"
    if flags:
        text += "需先处理以下证据缺口。" + "。".join(flags) + "。"
    else:
        text += "已具备部分定量证据，仍需人工核验独立性、适用范围和部署条件。"
    section("01　结论与适用范围", text + "\n申报用途为" + _note(business.get("purpose")) +
            "。业务限制为" + _note(business.get("limits")) + "。")

    sample = ("事件定义为" + _note(business.get("label")) + "。观察与表现窗口为" +
              _note(business.get("window")) + "。")
    if profile:
        scope = "开发段" if profile.get("scope") == "development" else "探索样本"
        sample += (f"{scope}共 {profile.get('n',0):,} 条，事件率 {_fmt(profile.get('rate'),True)}。")
    mode = config.get("mode") or config.get("method") or config.get("split")
    if mode in ("ratio", "random", "group_ratio"):
        sample += "比例留出仅说明当前抽样条件下的表现，不能证明时间外效果。"
    else:
        sample += "请核实客户跨段交叉、各期取值时点及标签成熟日，时间顺序本身不足以证明独立性。"
    section("02　样本、标签与划分", sample + "若仅有获批放款记录，不能据此推断拒绝客群表现。")

    retained = [f for f in features if f.get("name") in selected]
    high_iv = sum(_finite(f.get("iv")) and f["iv"] >= .5 for f in retained)
    sparse = sum(_finite(f.get("missing_rate")) and f["missing_rate"] >= .5 for f in retained)
    overrides = sum(f.get("recommendation") in ("观察","剔除") for f in retained)
    section("03　特征质量与处理",
            f"共分析 {len(features)} 项，选入 {len(selected)} 项。"
            f"匹配到的入模变量中，{high_iv} 项训练 IV 达到 0.5，{sparse} 项缺失率达到 50%，"
            f"{overrides} 项在建议观察或剔除后仍被保留。"
            "以上是排查线索。逐项核实数据源可得时点、特殊码、盖帽、手工切点及缺失处理，评估高 IV 是否来自信息穿越。")

    algorithm = _ALGOS.get(str(training.get("algo","")).lower(), "待核验")
    trials = training.get("trials") or []
    selection_method = training.get("selection_method") or "none"
    screening = training.get("screening") or {}
    selection_label = {"none":"未自动筛选","stepwise":"真实前向 Stepwise（训练段）",
                       "lasso":"真实 L1 逻辑回归 + Stepwise",
                       "shap_backward":"原生 SHAP / 路径贡献引导的后向剔除"}.get(selection_method, selection_method)
    text = (f"候选算法为{algorithm}，记录 {len(trials)} 次试验。特征筛选：{selection_label}，"
            f"候选 {len(training.get('candidate_features') or selected)} 项，最终 {len(selected)} 项。"
            "检查试验失败、搜索预算、版本及候选选择是否只使用开发数据。\n")
    if screening:
        text += (f"本次筛选证据记录 {len(screening.get('steps') or [])} 个步骤，"
                 f"停止原因：{screening.get('result',{}).get('stop_reason') or '正常完成'}。"
                 "逐步输入输出、参数、剔除理由与真实/不可用状态见报告附录；未执行或依赖不可用的步骤不作为证据。\n")
    elif training.get("screening_trace"):
        text += "存在旧格式筛选轨迹；该轨迹不代表完整第三方算法实现，正式上线前需按机构标准复核。\n"
    text += _metric_text("训练段", train) + "\n" + _metric_text("开发验证段", valid)
    ta = (train.get("metrics") or {}).get("auc")
    va = (valid.get("metrics") or {}).get("auc")
    if _finite(ta) and _finite(va):
        text += f"\n训练 AUC 减开发验证 AUC 为 {ta-va:+.4f}，需结合样本结构和不确定性解读。"
    section("04　训练与候选选择", text)

    text = _metric_text("测试段", test)
    package = test or valid
    scope = "测试段" if test else "开发验证段"
    if train.get("reference") and package.get("reference") == train["reference"]:
        text += f"\n{scope}相对固定训练得分分布的 PSI 为 {_fmt(package.get('psi'))}。"
    cal = package.get("calibration") or {}
    text += (f"校准截距 {_fmt(cal.get('intercept'))}，斜率 {_fmt(cal.get('slope'))}。"
             "这是诊断结果，未自动调整预测概率。")
    ci = package.get("rate_interval") or {}
    if ci:
        unit = "客户" if ci.get("unit") == "customer" else "记录"
        text += (f"\n{scope}事件率 95% 重抽样区间为 {_fmt(ci.get('low'),True)} 至 "
                 f"{_fmt(ci.get('high'),True)}，抽样单位为{unit}，共 {ci.get('reps')} 次。"
                 "区间不反映时间外偏移，也不适用于 AUC 或 KS。")
    rows = [r for r in package.get("monthly",[]) if _finite(r.get("auc"))]
    if rows:
        text += f"可展示 {len(rows)} 个月度切片，不插补缺月。"
    else:
        text += "无可披露的月度效果，跨期稳定性待补证。"
    ks=package.get("ks") or {}
    if ks.get("ks") is not None:
        text+=(f"\nKS 证据按预测概率由高到低累计，同分不拆并合并低支持相邻段；"
               f"实际 {ks.get('group_count')} 组，分组 KS {_fmt(ks.get('ks'))}，"
               f"全量阈值 KS {_fmt(ks.get('exact_ks'))}。页面、接口与本报告共用同一份 KS 明细。")
    else:
        text+="\n当前没有达到支持条件的 KS 分组证据。"
    section("05　验证、校准与稳定性", text)

    strategy = package.get("threshold") or {}
    text = f"{scope}事件概率阈值为 {_fmt(strategy.get('threshold'))}。"
    if strategy and not strategy.get("suppressed"):
        text += (f"阈值以上覆盖 {_fmt(strategy.get('share'),True)}，"
                 f"事件率 {_fmt(strategy.get('precision'),True)}，"
                 f"捕获率 {_fmt(strategy.get('recall'),True)}。")
    else:
        text += "阈值两侧支持不足或未评估，不披露分组结果。"
    if usable_shap:
        text += (f"\n解释方法为{_note(shap.get('method'))}，单位为{_note(shap.get('scale'))}，"
                 f"解释 {shap.get('n',0):,} 条，加和最大误差 {shap['max_error']:.3g}。"
                 "解释样本不替代全量验证，变量贡献仅描述模型行为。")
        if (shap.get("events") or 0) < 10:
            text += "事件组样本稀少，不宜推断分群贡献。"
    else:
        text += "缺少有效的 SHAP 加和证据，暂不引用贡献排序。"
    section("06　策略模拟与解释", text + "缺少收益、敞口与损失参数时，不估算利润。")
    section("07　部署前复核与责任",
            "数据负责人核对授权、抽样框、成熟度和特征时点。开发负责人逐条回放冻结版本，检查概率、评分和阈值决策的一致性。"
            "独立评审核验留出访问记录及人工例外。上线前补充影子运行、灰度与回滚证据，按月跟踪缺失、得分漂移、分群事件率和校准变化，另行签署告警阈值、复核日期及责任人。")
    return dict(title="信贷模型评审草稿", sections=sections)
