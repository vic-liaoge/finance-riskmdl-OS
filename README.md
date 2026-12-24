# Risk OS · 信贷建模工作台 dsh-v1（方案 B 完成版）

本机单用户的二分类信贷建模工作台。以 `v2` 为基线，在 `dsh-v1` 中完成已确认的方案 B：五条体验优化，以及与它们无法分离的最小可信数据底座。基础能力仍使用 Python 标准库、自有数值实现和本地静态 Web 资源。

本轮完成报告、限制和面向专家文档全量需求的后续路线见 [dsh-v1 方案 B 完成报告](../agent/dsh-v1-方案B完成报告.md)。浏览器验收截图在 [证据目录](../agent/evidence/dsh-v1/)。

## 1　启动

开发与验收基准为 macOS、CPython 3.13.13。启动器检查 Python ≥3.12，使用 POSIX 文件锁，只监听 `127.0.0.1`。默认数据目录为 `~/.risk-mdl-os/dsh-v1`，与旧版目录分开。

```sh
cd /Users/liao/project/risk-mdl-OS_DSH/dsh-v1
python3 -B launch.py --check
python3 -B launch.py
```

Mac 也可双击 [启动工作台.command](启动工作台.command)。终端保留运行，按 Ctrl+C 停止。入口含会话凭据，请勿转发。`--home DIR` 可指定其他私有数据目录；`--port 8765` 可固定端口；`--no-browser` 只打印入口。

首次体验可从“用合成数据体验”开始，依次确认样本划分、计算训练段画像、调整单一特征、训练、验证、测试评估和只读评审报告。

## 2　方案 B 的增量

- **特征规则版本化**：每个特征有独立、不可变的规则版本（规则、训练段分箱/WOE 参数、统计结果和内容摘要），单特征调整只计算当前特征。其他特征的规则、统计、调整次数与历史不变；每个特征默认最多 5 次手工调整，由后端强制。
- **历史选择与幂等**：界面可将任一历史规则版本设为当前训练版本；切换版本不增加调整次数。相同请求不产生新版本或新修订；失败不会写入半成品。训练显式绑定当前规则版本集，报告保存所用版本集的 ID、摘要及每个特征的版本 ID。
- **特征分箱组合图**：特征详情展示训练段的每箱记录数柱状图、事件率折线图、WOE 图、统计量、分箱表、规则版本、调整原因、调整历史与当前/历史状态。低支持箱以抑制原因呈现，不画伪造的零值。
- **统一 KS 证据**：按预测概率由高到低累计，同分不拆、低支持相邻段合并；参考 `input/建模代码总结/雨虹代码汇总/4.效果评估/r_eva.py` 的累计口径，并适配本地支持规则。每个评估分区返回同一份 `ks` 对象供页面、API 和报告使用，包含累计好坏样本、事件率、Lift、累计捕获率和 KS。KS 曲线纵轴根据实际范围自动取 nice ceiling，不再固定为 1；同时显示全量阈值精确 KS 与当前分组 KS 的区别。
- **真实特征筛选**：逻辑回归支持真实前向 Stepwise（训练段逻辑回归重拟合 + BIC）和真实 L1 惩罚逻辑回归（纯标准库 proximal gradient）+ Stepwise 精筛；树族支持用原生树/GBDT SHAP（路径贡献，沿用加和校验）引导的真实后向剔除。记录每一步的输入/输出变量数、参数、分区、剔除理由、实现名、停止原因和验证使用情况。未实现的 Boruta/Null Importance 明确不可用，不使用代理算法冒充；当前原生树输入仍是 WOE，证据中显式标注。
- **证据化评审报告**：报告正文保持 7 节，并新增与快照一同固化的证据附录：数据/管线/模型摘要、规则版本集、逐特征调整历史与前后变化、筛选步骤与剔除理由、模型训练试验、各分区 KS 明细、SHAP 摘要、限制列表。旧报告在后续调整后保持不可变；只读、撤销、过期和凭据边界沿用现有实现。

## 3　验证

```sh
cd /Users/liao/project/risk-mdl-OS_DSH/dsh-v1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -B -m unittest discover -s tests -p 'test*.py' -v
node --check web/app.js
node --check web/report.js
node --check tests/browser_e2e.mjs
node tests/browser_e2e.mjs
```

完整单元/工作流/协议测试使用临时目录和合成数据；当前完成验收时为 **89 项通过，3 项可选依赖测试跳过**。真实浏览器验收使用本机 Google Chrome 无头模式，通过 Chrome DevTools Protocol 走完“合成上传 → 冻结 → 特征画像 → 单特征调整 → 历史版本切换 → 真实 Stepwise → KS → SHAP → 测试评估 → 只读报告证据附录”，并检查 1440、1024 和 390 像素下无页面级横向溢出。截图由脚本写入 `agent/evidence/dsh-v1/`。浏览器验收依赖本机 Chrome，不属于基础单元测试的必需依赖；其他操作系统、浏览器和真实业务数据未在本轮验收。

## 4　环境、Agent 与数据边界

- `XGBoost`、`LightGBM`、`Optuna TPE` 仍为可选项，见 [requirements-optional.txt](requirements-optional.txt)。当前环境未安装这些包；未通过依赖检查的算法和方法会显示不可用，不会用其他算法替代。本轮没有新增第三方运行依赖。
- Agent 接入沿用 `risk_os/mcp.py` 的受限 stdio 工具：只查询阶段、摘要、状态并在本机打开工作台/报告，不读取原表或客户明细。真实 Codex、DSH、WorkBuddy、Trae 客户端联调仍未在本轮完成。
- 数据目录和原始 CSV 继续保留在 `~/.risk-mdl-os/dsh-v1`（或 `--home` 指定目录）；详见 [启动工作台.command](启动工作台.command) 与源码。报告只能通过本机会话凭据读取，撤销或过期后拒绝访问；网页禁复制/下载只是降低误操作，不能阻止截图、开发者工具或宿主读取。
- 继续使用 `python3 -B scripts/agent_config.py --format ...` 生成 Agent 配置示例；技能引导见 [SKILL.md](skills/risk-workbench/SKILL.md)。
