# Risk OS · 信贷建模工作台 V2 RC2（迭代版）

本机单用户的二分类建模工作台。首次使用建议从 9,000 条内置合成记录开始，完整走过样本、特征、训练、验证、评审。基础版采用 Python 标准库、自有数值实现和本地静态 Web 资源，运行无需 Node、数据库服务、API 密钥或联网安装。

[产品功能说明书](../agent/V2-产品功能说明书.md)　·　[验收记录及限制](../agent/V2-验收记录.md)　·　[数据与特征](../agent/V1-数据与特征口径.md)　·　[模型与指标](../agent/V1-模型与指标口径.md)

## 1　启动

开发基准为 Apple Silicon、macOS 26.3.2、CPython 3.13.13。启动器检查 Python ≥3.12，使用 POSIX 文件锁。本轮未验收 Windows、Linux 或其他 Python 版本。Mac 可双击 [启动工作台.command](启动工作台.command)，也可在本机终端进入本目录执行下列命令。压缩包解压后请保留同级的 `agent` 目录。

```sh
cd /Users/liao/project/risk-mdl-OS/v2
python3 -B launch.py --check
python3 -B launch.py
```

启动器只监听 `127.0.0.1`，默认让系统选空闲端口并打开浏览器。终端保留运行，按 Ctrl+C 停止。`--port 8765` 指定端口，`--no-browser` 打印一次入口。入口含会话凭据，请勿截图、转发或放入聊天。会话从进程启动起有效 12 小时。超时请停止原进程再启动。遇到 `Operation not permitted` 说明当前执行环境不允许监听，本轮受限终端即为此状态。使用允许本机回环监听的受信终端，勿改为公网监听。

### 五分钟体验

1. 点击“用合成数据体验”。可打开“分步引导”。核对目标 `target`、客户键 `customer_id`、日期 `application_date`。按比例 70/15/15 冻结，查看开发段。
2. 进入特征分析并确认计算。点击 `debt_ratio`，查看训练段统计和 WOE。可尝试手工切点 `0.2,0.5,0.8`，应用后重新核对勾选项。
3. 选择逻辑回归、固定参数、AP。预览并训练。对照开发验证段与训练段，查看曲线、校准和分层。计算 1,000 条分层 SHAP。
4. 演练时可以锁定候选，另行确认解封测试并评估。真实业务须先结束选模和定阈值。只想看草稿时可直接进入“整理评审报告”。
5. 确认有效期，生成并打开只读报告。撤销后再试访问。版本记录可查看历史结果、对照验证表现及撤销旧报告。

## 2　环境与增强功能

基础算法为逻辑回归、决策树、GBDT。原生树解释与线性解释不依赖第三方 SHAP 包。默认串行执行计算任务。可选 `RISK_OS_ACCELERATE=1 python3 -B launch.py` 会尝试用本机 C 编译器编译随附的直方图加速代码，需要可用开发工具。默认关闭。

只有增用 XGBoost、LightGBM、Optuna TPE 才需要 [requirements-optional.txt](requirements-optional.txt)。这是直接依赖的候选固定版本，传递依赖尚未完成锁定。需有获准的包源、当前 CPU 架构对应的二进制包和 OpenMP 运行库。以下由部署人员在获准环境按需执行。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-optional.txt
.venv/bin/python -B launch.py --check
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B launch.py
```

主机缺少 `libomp` 时，先按机构软件管理方式安装对应运行库。未通过检查的模型会显示不可用，不会用其他模型冒充。运行期间不会下载包。当前为候选版本，未提供增强版离线安装包、签名更新、生产迁移或一键回滚。

## 3　Agent 接入

先正常启动本机工作台，再在同一台设备上运行受限 stdio 适配器。可在另一终端使用同一 Python 环境输出示例。命令只打印配置，不修改现有客户端。

```sh
python3 -B scripts/agent_config.py --format codex
python3 -B scripts/agent_config.py --format dsh
python3 -B scripts/agent_config.py --format json
```

Codex 使用 TOML 片段。DeepSeek Harness 可参考标注 stdio 的示例。WorkBuddy、Trae 和其他客户端在支持本地 stdio 时映射 JSON 的 `command` 与 `args`，以目标版本配置界面为准。使用自定义 `--home` 时，启动器和配置脚本两边都指定同一路径。把 [SKILL.md](skills/risk-workbench/SKILL.md) 所在目录放入宿主批准的技能目录，或将其作为项目引导指令。验收时先发现六个 `risk_` 工具，再在合成项目上核对引导、暂停、恢复、摘要和报告。各客户端实机联调仍待完成。

MCP 仅可查阶段、有限摘要并让服务端打开本地网页。确认、原表和密钥均留在用户浏览器及工作台路径内。MCP 约束无法拦截客户端自身已有的普通磁盘或终端权限。若客户端可以任意读盘，须另行做隔离评审，不能据此宣称宿主无法看到明细。

## 4　数据与维护

- 默认数据目录为 `~/.risk-mdl-os/v2`，须为私有目录，权限 700。包含原始 CSV、分区、转换规则、模型、版本、任务和审计 SQLite 数据库，以及运行中的桥接标记。不会自动清理。避免同步盘、代码仓库和多人共享目录。
- 报告撤销或过期只限制网页访问，不删除原始数据和版本。关闭服务不删除历史。备份前先停止服务，按机构授权整体保护目录，不能只复制 SQLite 或刻意丢失留出账本。没有内置静态加密、独立审批或到期销毁。
- 启动时中断任务标为失败，使用最近一次提交版本。训练按试验间及内部检查点协作取消，部分计算不能立即中止。新一次训练需要重跑，不能接续部分试验。
- 默认本机规则解读。外部调用必须先确认目的地和内容。切勿在业务说明、字段名或实验名中放入证件、合同号、密钥或原始客户值。
- 编辑 [产品功能说明书](../agent/V2-产品功能说明书.md) 的默认配置区后，在本目录先运行 `python3 -B scripts/sync_spec.py`，再加 `--apply` 应用。刷新网页生效。普通文字改动需要开发和回归。

## 5　自检与开发

```sh
python3 -B -m unittest discover -s tests -v
node --check web/app.js
node --check web/report.js
python3 -B scripts/sync_spec.py
```

测试在临时目录运行，Node 24.15.0 用于视图函数测试。仅在获准的原项目环境可另行执行 `python3 -B scripts/check_sample.py ../input/sample-data.csv`，按约定业务列名执行开发段检查并输出汇总。样本不随包分发。该命令会在临时私有目录创建本机副本，正常退出时清理，不会评估测试集。

核心入口为 `launch.py`、`risk_os/workflow.py`、`risk_os/server.py`、`risk_os/mcp.py`。页面由 `web/` 静态文件提供。数据契约在 `risk_os/dataset.py` 和 `features.py`，算法在 `models.py`，指标在 `evaluation.py`，报告和受限解读在 `insights.py`。版本与留出账本在 `store.py`。工作目录内不应包含任何客户业务数据。


## V2 优化功能

- 上传后提供显著的样本结果解读入口，并支持当前项目补充 CSV；导入上限 200 MiB，超过 500 MiB 提示联系作者。
- 产物目录按 `mdl_<文件名>` 组织，保存 manifest 和补充文件摘要。
- 特征分析增加 CV、调整次数、可点击详情、WOE 图形及调整历史提示。
- 模型训练按数值、分类特征分组展示，手动调整变量有颜色标记，并在高相关组合入模时阻断；训练段提供透明的 Stepwise/L1/Boruta 代理筛选入口与轨迹。
- 模型验证支持 5/10/20 组风险分段和自定义切点，输出累计好坏样本及 KS 表。
- SHAP 返回重要性、蜂群、交叉、热图、依赖及局部瀑布/力图所需的受控汇总数据。
- 测试评估页提供重新训练入口，保留上一次模型结果并回到训练阶段。

V2 仍需在真实浏览器、可选算法依赖、四类 Agent 客户端和 GitHub 目标仓库中完成最终验收。
