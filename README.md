# Delta Escort AI Agent

面向**《三角洲行动》护航 / 陪玩派单工作室**的智能约局与咨询系统。

FastAPI + LangChain + FAISS + SQLite + 多 Agent 协作，实现意图识别、RAG 套餐咨询、护航员智能匹配、**可解释报价**、订单状态机、客户画像与主动召回。

它的目标不是做一个预约表单，而是把护航工作室客服被几十个私聊同时轰炸时的高频判断交给机器：**听懂客户要什么 → 算清这一单多少钱 → 确认能不能排上 → 落单 → 记得住这个人下次喜欢什么**。

> 设计取舍见 [docs/设计说明.md](docs/设计说明.md)，接口调试见 [docs/postman/README.md](docs/postman/README.md)。
> 想把这个项目讲清楚（面试 / 答辩），看 [docs/项目详解与面试手册.md](docs/项目详解与面试手册.md)：
> 架构拆解 + 69 道带答案的面试题 + 追问链 + 白板设计题 + 代码走读路线。
> 要看具体某段代码为什么这么写，看 [docs/代码精读.md](docs/代码精读.md)：六组核心函数的行内注解。

---

## 0. 术语速查

| 术语 | 含义 |
|---|---|
| 三角洲行动 | 战术射击游戏，含**烽火地带**（撤离类，带物资出局）与**全面战场**（大战场、有排位） |
| 护航 | 高水平玩家带着客户一起玩，负责掩护、带路、打输出、把人和物资安全带出局 |
| 护航员 / 打手 | 提供护航服务的玩家，工作室的核心产能 |
| 老板 / 客户 | 下单购买护航服务的玩家 |
| 上号 | 客户把账号交给护航员代打（风险最高的形态，系统对其有专门约束） |
| 保底 | 承诺"没拿到约定收益就补局"的条款，纠纷高发点 |
| 档期 | 护航员可接单的时间段与**一车可带人数** |
| 单护 / 双护 | 一次点 1 位或 2 位护航员；**双护是价目表基准价，单护按 70%**，所以双护一定更贵 |
| 保底 / W | 保底收益额度，单位「万哈夫币」。**报价按 W 档位算，不是按局数** |

---

## 项目背景

最近在《三角洲行动》里点了几次护航，下单过程本身很割裂：先在群里问套餐，客服丢一张价目表图；再报模式、地图、段位和想玩的时间；客服去问"这个点谁在"；等半天回一句"X 号位满了，换一个？"；改约要重新对齐；打完还要确认尾款和补局。

站在客服那一侧，是一张被几十个私聊同时轰炸的屏幕：

- **套餐咨询重复度极高** —— 保底怎么算、冲段怎么计价、能不能退，一天回答几十遍
- **档期靠人脑** —— 谁几点上线、能带几个人，全在脑子里，撞单和放鸽子是常态
- **报价靠心算** —— 保底多少 W、哪个套餐、手游还是 PC、单护还是双护，几个维度叠起来，报错一次就是一次售后
- **客户偏好记不住** —— 老客户说过"只打零号大坝、不要话太多的"，下周换个客服就全忘
- **售后无据可查** —— 谁先约的、承诺了什么保底，全靠翻聊天记录

所以用 Agent 重构：先听懂需求，再把咨询、匹配、报价、订单、售后分给对应的专业 Agent，客服只处理真正需要人判断的异常。

---

## 角色与痛点

| 角色 | 关注点 | 系统替他做什么 |
|---|---|---|
| 下单客户 | 上分效率、物资收益、价格透明、准时开局、账号安全 | 秒回套餐问题、按偏好推荐护航员、给出确定报价、开局提醒 |
| 护航员 | 接单量、档期不撞车、结算清楚 | 档期可视、自动派单、接单上限保护、订单留痕 |
| 客服 / 派单员 | 同时处理 N 个会话、不撞单、不报错价 | 承接常规问答与派单，异常转人工 |
| 工作室老板 | 转化率、复购、利用率、口碑 | 画像看板、偏好沉淀、产能统计 |

---

## 核心能力

- **智能任务分类**：判断客户是在**咨询套餐**、**约局下单**、**改约退款**，还是**无关闲聊**，路由到对应 Agent。
- **多 Agent 协作**：调度台 / 咨询 / 约局 / 客户画像四个 Agent 分工，单个模块不膨胀。
- **RAG 知识咨询（混合检索）**：稠密（FAISS，L2 归一化 → 内积即余弦）**＋** 稀疏（BM25）双路召回 → **RRF 融合** → **CrossEncoder 重排**（不可用则跳过） → 流式回答。每条结果带检索轨迹（两路各排第几、RRF 分、重排分），可解释也可排查。知识库承载套餐规则、计价口径、保底与退款条款、地图攻略、风险告知。
- **ReAct 主管 Agent**：把咨询 / 约局 / 画像封装成工具，由主管按 `Thought → Action → Observation` 规划调用（最多 4 步）；约局进行中走**粘性路由**直接续约局，不让规划打断多轮槽位。
- **工具治理**：工具白名单（模型编不出来）、风险分级（read / write / high，high 拒绝执行）、参数校验、**审计日志**（`audit_logs` + 按 `trace_id` 复盘）。
- **分层记忆**：会话短期窗口 + 长期 `memory_items`；召回分 = 语义 0.6 + 时效 0.3 + 重要度 0.1，Top-5；窗口占用 60% 时把旧消息压成一条摘要记忆。
- **AutoDream 沉淀**：累计 5 次会话且间隔 24 小时后，增量回放行为流水（checkpoint 保证幂等），抽取 mode/map/escort/budget 偏好并写回；同值去重、异值记冲突，任务锁 10 分钟 TTL 防并发。
- **EDD 评估与门禁**：路由 / 槽位 / RAG / 计价 / 安全五组用例，`eval_report.py --strict` 接进 CI，指标退化就红。
- **运行指标**：`GET /api/agent/metrics` 从审计表聚合成功率 / P50 / P95 / token / 最大步数，数字可追溯到具体 trace。
- **可观测**：OpenTelemetry 追踪（`OTEL_ENABLED=true` 启用，未启用时零开销），ReAct 的规划与每次工具调用各落一个 span。
- **智能约局匹配**：按 模式 / 地图 / 性别 硬过滤 → 档期与席位校验 → 口碑排序；支持单护 / 双护，双护要凑齐两位可用的人，凑不齐会直说而不是悄悄降级。
- **可选择性别**：护航员分男女，客户可指定「要个女护航员」，指定性别不影响价格。
- **可解释报价**：按**保底收益（W）**查价目表档位，再乘端（手游 / PC）与单双护系数；
  逐项列出「命中哪个档位、为什么是这个价」，快照写进订单，事后可原样回放对账。
- **订单状态机**：待确认 → 已派单 → 进行中 → 已完成，另有取消与售后，非法迁移在代码层拒绝。
- **客户行为画像**：从下单轨迹推导常点护航员、偏好模式 / 地图 / 时段 / 预算，驱动召回。
- **个性化提醒**：沉睡召回、偏好护航员上线提醒（LLM 润色，模型不可用时回落模板）。
- **合规前置校验**：未成年人、上号风险告知、绝对化话术、大额转人工——写在 Service 里，不靠提示词。
- **可降级启动**：没有 LLM / Embedding 也能起服务，检索退化为关键词匹配，对话给出明确提示。
- **MCP 服务端**：把赛季进度、版本更新、维护计划、系统状态、报价试算暴露成标准 MCP 工具，
  Claude Code / Cursor / Claude Desktop 可直接调用（见 [docs/mcp](docs/mcp/README.md)）。

---

## 一次下单的完整链路

```text
客户私聊（模式 / 地图 / 保底收益 / 时间 / 偏好）
    ↓
[调度台] 意图分类 → order / query / aftersale / other
    ├─ query      → [咨询 Agent] RAG 检索 → 流式回答
    ├─ order      → [约局 Agent]
    │                 ├─ 抽取参数（JSON，脏输出可修复）
    │                 ├─ 缺信息追问（缺模式 / 缺时间）
    │                 ├─ 护航员匹配（技能过滤 → 档期席位 → 偏好排序）
    │                 ├─ 报价（逐项明细 → 快照）
    │                 ├─ 合规校验（未成年 / 上号 / 大额）
    │                 └─ 落单 + 占档期（hold）→ 付定金转 busy
    └─ aftersale  → [约局 Agent] 查最近一单 → 给出可执行建议
    ↓
[客户画像] 记录行为 → 刷新偏好 → 沉睡召回
```

### 关键规则

| 环节 | 规则 |
|---|---|
| 信息收集 | **缺什么一次问全**：模式 → 时间 → 单护/双护 → 保底收益 → 套餐 → 护航员偏好（可指定性别），编号列出让人一句话回全；问一次不答才取默认值，并在摘要里标注 |
| 匹配 | 模式/地图不熟直接剔除，不做"凑合推荐"；点名的人约不上才给替补并要求确认 |
| 报价 | **按保底收益（W）计价**：价目表档位 × 端（手游/PC）× 单双护（单护 70%）；生成快照、**先出摘要让客户确认**，确认后才建单；订单创建后价格不变，改价走改单 |
| 改约 | 开局前 > 2 小时免费；≤ 2 小时需手续费；已开局只能补局 |
| 退款 | 未开局可退；已开局走售后人工，补局优先于退款 |
| 转人工 | 金额超 2000、未成年人、账号纠纷 |

---

## 系统架构

严格五层，**下层不能反向调用上层**：

```text
Web & Application Layer     app.py, web/
    ↓
API Layer                   api/            请求编排、响应封装
    ↓
Agents Layer                agents/         意图路由、对话流程、话术
    ↓
Services Layer              services/       计价、合规、匹配、状态机、检索
    ↓
DB Layer                    db/             模型、会话、Repository
```

### 允许的调用方向

- Web → API
- API → Agents 或 Services
- Agents → Services
- Services → DB

### 禁止的调用方式

- 下层反向调用上层
- Web 绕过 API 直接访问 Services / DB
- Agents 绕过 Services 直接访问 DB
- Services 调用 Agents / API / Web

### 两条关键边界

1. **计价与合规在 Service，不在 Agent。** Agent 只负责听懂和组织话术；`QuoteService` / `ComplianceGuard` 是纯逻辑，可单测、可回放。换模型不会算错钱。
2. **合规校验放在创建订单的入口，而不是提示词里。** 提示词能被绕过，`if` 不能。

---

## Agent 设计

### 调度台（TaskClassificationAgent）

```text
客户输入 → 意图分类 → 路由 → 响应协调
```

判断 order / query / aftersale / other，维护会话状态，处理无法分类的问题。分类失败时倾向"咨询"而非"拒绝"——误伤客户的代价比误判类型高。

### 咨询 Agent（ConsultantAgent）

```text
分类 → 知识检索 → FAISS（归一化余弦）→ 流式回答
```

知识库覆盖：套餐与价格、服务规则、玩法攻略、风险告知、营业流程。提示词硬约束：不承诺绝对收益、不主动推销上号、不判定对局纠纷。流式走真 `astream`，首字立即可见。

### 约局 Agent（OrderAgent）

```text
分类 → 抽参 → 补全追问 → 匹配 → 报价 → 合规 → 落单
```

- 抽取器能修复脏 JSON（代码块、前后缀说明、尾逗号），失败会标记 `_parse_failed` 而不是把所有字段填"未知"
- 草稿跨轮累积，客户可以分三次说完需求
- 点名的人约不上时给出同技能替补并要求确认，确认后直接锁档期

### 客户画像 Agent（CustomerBehaviorAgent）

```text
行为记录 → 偏好更新 → 画像分析 → 召回候选 → 话术生成
```

判定逻辑（沉睡天数、偏好护航员是否在线）是纯代码；LLM 只负责把结论说得像人话，失败回落模板。

---

## 关键设计决策

### 1. 用任务分类降低复杂度

不做一个全能 Agent。咨询、约局、售后的逻辑彼此独立，新增能力只需加一个分支。

### 2. 用 RAG 回答专业知识

套餐条款、计价口径、退款规则都放在知识库维护。让大模型自由发挥的代价，是一次退款纠纷。

### 3. 计价必须可解释、可回放

报价不是"一个数字"，而是一份逐项明细 + 完整输入因子。客户质疑时按快照重算，结果必须一致（有测试保证）。这也是把计价放在 Service 而不是提示词的原因。

### 4. 稀缺资源用"档期 + 席位"双维建模

护航员能同时带 2–4 位老板（一车多座）。所以可接单的判断是：

```
该时段已占席位 + 本单席位 ≤ concurrent_limit
```

时段重叠本身不算冲突，**席位超限才算**。

### 5. 用行为数据驱动复购

记录咨询与下单轨迹，下次推人直接命中"他常打烽火地带、只约晚上、话不多"，而不是每次从零问。

### 6. 可降级优于起不来

没配 embedding → 关键词检索仍有结果；没配 LLM → 页面与订单能力照常，对话明确告知。**服务能起，比功能齐全更重要。**

---

## 技术栈

- **后端**：FastAPI、Uvicorn
- **AI 框架**：LangChain（`langchain-core` + `langchain-openai`）
- **模型接入**：OpenAI 兼容格式（Qwen / DeepSeek / Zhipu / OpenAI），支持 Azure OpenAI
- **向量检索**：FAISS（`IndexFlatIP` + L2 归一化）
- **数据库**：SQLite、SQLAlchemy
- **流式**：AsyncGenerator（纯文本流 + `[THOUGHT]/[REPLY]` 标签）
- **前端**：Jinja2 模板、手写 CSS（无 CDN 依赖）
- **外部信息**：预留 MCP 位（版本 / 赛季 / 维护公告）
- **配置**：python-dotenv
- **后台任务**：schedule
- **测试**：pytest、pytest-asyncio、`FakeListChatModel`（全程离线）

---

## 项目结构

```text
Delta Escort AI Agent/
├── agents/                            # 智能层（只调用 Services）
│   ├── task_classification_agent.py   # 调度台主控
│   ├── order_agent.py                 # 约局主控
│   ├── consultant_agent.py            # 咨询主控（RAG）
│   ├── customer_behavior_agent.py     # 画像与召回
│   ├── task_classification/           # 分类器 / 状态机 / 路由 / 兜底
│   ├── order/                         # 抽参 / 匹配 / 话术 / 编排
│   ├── consultant/                    # 检索 / 提示词 / 生成
│   └── customer_behavior/             # 记录 / 偏好 / 分析
├── api/                               # API 层
│   ├── chat_handler.py                # 会话池 + 流式入口 + 后台任务
│   ├── order.py                       # 报价 / 下单 / 状态流转 / 改约
│   ├── escort.py                      # 护航员 / 可接单查询 / 档期看板
│   ├── chat_jobs.py                   # 提问受理 / 进度查询（后台生成）
│   ├── agent.py                       # ReAct 规划 / 工具白名单 / 审计查询 / 运行指标
│   ├── memory.py                      # 长期记忆：写入 / 召回 / 列表
│   ├── dream.py                       # AutoDream：状态 / 触发 / 历史
│   ├── knowledge.py                   # 知识库 CRUD + 检索
│   ├── consultation.py                # 咨询问答
│   ├── task.py                        # 纯意图分类
│   ├── customer_behavior.py           # 画像 / 召回
│   └── core/                          # 响应模型、异常处理
├── services/                          # 业务层（只调用 DB）
│   ├── price_table.py                 # 价目表（按保底收益 W 分档，手游/PC 双端价）
│   ├── quote_service.py               # 按档位计价 + 快照回放
│   ├── guard_service.py               # 合规校验 + 话术清洗
│   ├── order_service.py               # 订单状态机 + 改约 + 售后
│   ├── escort_service.py              # 护航员与档期（席位约束）
│   ├── knowledge_service.py           # 知识库 + 三段式检索编排
│   ├── memory_service.py              # 分层记忆：加权召回 + 滚动摘要
│   ├── dream_service.py               # AutoDream：增量回放 + 去重/冲突 + 检查点
│   ├── audit_service.py               # 工具调用审计
│   ├── eval_service.py                # EDD 评估（5 组用例 + 阈值）
│   ├── escort_similarity.py           # 专长相似度替补
│   ├── telemetry.py                   # OpenTelemetry（可降级）
│   ├── retrieval/                     # 检索算法：分词 / BM25 / RRF / 重排
│   ├── text_embedding.py              # 归一化 / 缓存 / 检索工具
│   ├── customer_behavior_service.py   # 画像与偏好
│   └── recommendation_service.py      # 召回规则 + 定时任务
├── db/                                # 数据层
│   ├── models.py                      # 7 张表
│   ├── db_router.py                   # 单例路由器
│   ├── base/                          # 会话管理、抽象接口
│   └── repositories/                  # 4 个 Repository
├── mcp_server/                        # MCP 服务端（stdlib 实现，零新增依赖）
│   ├── protocol.py                    # JSON-RPC 2.0 / stdio 协议
│   ├── tools.py                       # 8 个工具（赛季/版本/维护/状态/报价/档期）
│   └── resources.py                   # 只读资源快照
├── config/                            # 常量枚举、时区、库配置、模型工厂、赛季日历
├── web/                               # 路由 + 6 个页面 + 静态样式
├── scripts/                           # setup.ps1 / smoke_test.ps1 / 数据复位
├── tests/                             # 381 项离线测试
├── docs/                              # 设计说明、面试手册、代码精读、Postman、MCP
├── .github/workflows/                 # CI / Release / Deploy
├── data/                              # SQLite（gitignore）
├── app.py                             # 应用入口
├── Dockerfile / .dockerignore
├── docker-compose.yml                 # 本地构建运行
├── docker-compose.server.yml          # 服务器拉镜像运行
├── requirements.txt / requirements-dev.txt
├── ruff.toml
├── pytest.ini
├── run.ps1 / run.bat                  # 一键启动
└── .env.example
```

---

## 数据模型

| 表 | 作用 | 关键字段 |
|---|---|---|
| `escorts` | 护航员 | **gender**、modes / maps（JSON）、rank_tier、play_style、tier、accepts_account_share、`concurrent_limit` |
| `escort_availabilities` | 档期占用 | start/end、`slots`、status(hold/busy)、order_id（唯一） |
| `orders` | **约局订单** | order_no、mode/package、**target_w（保底收益）/ platform（手游·PC）**、rounds（仅排位冲段）、**escort_ids / escort_names / escort_count**、`quote_snapshot`、total_amount、deposit_status、status |
| `knowledge_documents` | 知识条目 | content、category、keywords、embedding（JSON）、is_active |
| `customer_behaviors` | 行为流水 | action_type、action_data（JSON）、escort_id |
| `customer_preferences` | 偏好 | preference_type、confidence_score（唯一约束去重累加） |
| `customer_recommendations` | 召回记录 | type、content、is_sent |

### 订单状态机

```text
PENDING ──dispatch──> DISPATCHED ──start──> ONGOING ──complete──> COMPLETED
   │                       │                   │                    │
   └─cancel─> CANCELLED    └─cancel─> CANCELLED└─aftersale─> AFTERSALE┘
                                                    │
                                    COMPLETED <──resolve(补局/结案)
```

迁移白名单在 `config/constants.py:ORDER_TRANSITIONS`，非法迁移直接拒绝。

---

## 风险与合规边界

写在 `services/guard_service.py`，创建订单的路径必经此处。

| 风险 | 系统约束 | 实现 |
|---|---|---|
| 账号安全 | 不采集账号密码；上号需先确认风险告知；不接上号的护航员不会派上号单 | `account_share_no_ack` + escort 过滤 |
| 未成年人 | 未满 18 岁拒绝自助下单；深夜时段拦截 | `minor_not_allowed` / `minor_late_night` |
| 绝对化承诺 | 话术出现"百分百/必出/包上分"即拦截并改写；流式回答事后补更正 | `check_message` / `sanitize` |
| 大额资金 | 单笔 > 2000 元转人工复核，不直接成单 | `amount_manual_review` |
| 已开局纠纷 | 不做自助退款，强制走售后；补局优先 | `check_refund` + 售后状态 |
| 外挂代练 | 知识库与提示词统一拒绝，不提供任何脚本化代练 | 知识库「风险告知」分类 |

---

## 性能

端到端延迟（提交 → 回答完成，实测 4 类问题）：

| 场景 | 耗时 |
|---|---|
| 咨询价格 | ~6.3s |
| 约局（信息不全） | ~6.9s |
| 闲聊问候 | ~3.1s |
| 合规拒答 | ~3.2s |

四个优化点：关思考链（60s→2s）、限制输出长度、工具终结规划（省一步模型调用）、
启动预热重排模型。详见 [docs/设计说明.md](docs/设计说明.md) 第 16 节。

## 快速开始

### 1. 一键配置（推荐）

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

会创建 `.venv`、安装依赖、生成 `.env`、建好 `data/`。

### 2. 填写 `.env`

```env
MODEL_PROVIDER=qwen
LLM_API_KEY=your_llm_api_key_here
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus

EMBEDDING_PROVIDER=qwen
EMBEDDING_API_KEY=your_embedding_api_key_here
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v3
```

> **不填也能跑**：没有 Key 时服务以降级模式启动（关键词检索 + 对话提示），
> 页面、报价、下单、状态机全部可用。

### 3. 启动

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
# 或双击 run.bat，换端口： .\run.ps1 -Port 8001
```

> **`run.bat` 怎么用**：在资源管理器里双击即可（会自动 `cd` 到脚本目录并调 `run.ps1`）；
> 也可以在终端里 `.\run.bat`，想换端口就 `.\run.bat 8001`（参数会原样透传）。
> 它是纯 ASCII 文件——`cmd.exe` 按 OEM 代码页解析 `.bat`，写中文注释会导致整行被拆错、
> 报「不是内部或外部命令」，所以这里刻意不放中文。
>
> **`.ps1` 必须带 UTF-8 BOM**：Windows PowerShell 5.1 读取无 BOM 的 UTF-8 脚本时按 ANSI(GBK)
> 解析，中文注释会变乱码并触发语法错误（`run.ps1` 曾因此完全起不来）。
> 这两条都有测试守着：`tests/test_script_encoding.py`。

访问：

- 约局台：http://127.0.0.1:8000
- 接口文档：http://127.0.0.1:8000/docs
- 健康检查：http://127.0.0.1:8000/healthz

---

## 测试

> 想用 Postman 手测接口的话，直接导入 [docs/postman/Delta-Escort.postman_collection.json](docs/postman/Delta-Escort.postman_collection.json)，
> 36 个请求覆盖全部端点，说明见 [docs/postman/README.md](docs/postman/README.md)。

```powershell
.\.venv\Scripts\python.exe -m pytest          # 381 项，全程离线
powershell -ExecutionPolicy Bypass -File .\scripts\smoke_test.ps1   # 起服务打真实接口
```

| 文件 | 覆盖 |
|---|---|
| `test_quote_service.py` | 按 W 档位计价、单/双护价差、手游与 PC 价差、快照可回放 |
| `test_guard_service.py` | 未成年 / 上号 / 大额 / 绝对化话术 / 改约退款规则 |
| `test_escort_availability.py` | 席位并发、跨单拼车、释放、营业时段 |
| `test_order_service.py` | 状态机、非法迁移、改约回滚、取消退款、售后补局 |
| `test_input_parser.py` | 脏 JSON 修复、同义词归一、失败识别 |
| `test_task_classifier.py` | 四类分类、啰嗦输出、模型故障兜底 |
| `test_knowledge_service.py` | 种子数据、稀疏检索、增删改触发重建 |
| `test_order_agent.py` | 端到端下单、缺信息追问、售后查询、排不上提示 |
| `test_game_calendar.py` | 赛季区间与进度、维护窗口四种状态、版本信息、自定义日历文件 |
| `test_mcp_protocol.py` | MCP 握手与版本协商、工具清单与调用、资源读取、错误码 |
| `test_retrieval.py` | 分词（不索引单字）、BM25（IDF / 长度归一 / 空结果）、RRF（权重 / 确定性）、重排降级、端到端三段式 |
| `test_prompt_roles.py` | 系统/用户消息分离、防注入、max_tokens 透传、空回答降级重试 |

| `test_react.py` | ReAct 解析容错、白名单拒绝、风险拦截、步数上限、轨迹字段 |
| `test_supervisor_routing.py` | ReAct 主管路由、粘性路由、分类器回退 |
| `test_audit.py` | 审计写入/按 trace 查/截断/失败不影响主流程 |
| `test_memory.py` | 三因子召回、半衰期、摘要阈值、接口形状 |
| `test_eval_gate.py` | EDD 指标阈值门禁 |
| `test_escort_similarity.py` | 专长相似度（Embedding / 词面降级） |
| `test_metrics.py` | 成功率 / P50/P95 / token / 最大步数聚合，token 采集，接口降级 |
| `test_telemetry.py` | OTel 启停、空操作、SDK 缺失降级 |
| `test_dream.py` | AutoDream 触发/幂等/去重/冲突/任务锁 |
测试全部使用假模型，**不需要联网也不需要 API Key**。

---

## MCP 服务端

把「赛季 / 版本 / 维护 / 系统状态 / 报价」做成标准 MCP 工具，外部 AI 客户端可直接调用。
细节见 [docs/mcp/README.md](docs/mcp/README.md)。

```powershell
# 生成客户端配置（把 __PROJECT_DIR__ 换成实际路径）
(Get-Content .mcp.json.example -Raw) -replace '__PROJECT_DIR__', (Get-Location).Path.Replace('\','/') | Set-Content .mcp.json -Encoding UTF8
```

| 工具 | 回答什么问题 |
|---|---|
| `get_season_status` | 赛季还剩几天、进度多少、下赛季何时开 |
| `get_season_changes` | 这个赛季改了什么 |
| `get_version_info` | 当前版本号与更新要点 |
| `get_maintenance_schedule` | 是否在维护、未来几天的维护窗口 |
| `get_system_status` | 能不能下单、缺什么、降级成什么样 |
| `quote_escort_order` | 某套餐某保底多少钱 |
| `check_escort_availability` | 某时段谁有空 |
| `list_seasons` | 赛季清单 |

数据在 `config/game_calendar.json`，**改数据不改代码**，客户端下次调用即生效。

> 实现上没有用官方 `mcp` SDK：它要求 `starlette >= 0.49`，会把本项目的 FastAPI 搞挂。
> MCP 的 stdio 传输只是「一行一个 JSON-RPC 消息」，用标准库实现反而零依赖、不易碎。

```powershell
python -m mcp_server --selftest    # 协议自检
python scripts/mcp_smoke.py        # 端到端自检（真起子进程走 stdio）
```

---

## 部署与 CI/CD

### 1. 本地 / 服务器用 Docker 跑

```bash
cp .env.example .env      # 填模型 Key；不填也能起，只是对话不可用
docker compose up -d
# http://127.0.0.1:8000
```

`docker-compose.yml` 是本地构建；服务器上用 `docker-compose.server.yml` 拉 GHCR 镜像：

```bash
export IMAGE=ghcr.io/wjhwjh12315-jpg/delta-escort-ai-agent:latest
docker compose -f docker-compose.server.yml pull
docker compose -f docker-compose.server.yml up -d
```

> **镜像名和仓库名是分开的**。仓库叫 `-agent-`，但 Docker 镜像路径的每一段
> 都不能以 `-` 开头或结尾，所以工作流里固定使用合法名 `delta-escort-ai-agent`。
> 想改镜像名就改 `release.yml` 和 `deploy.yml` 里的那一行。

SQLite 挂在宿主机 `./data`，重建容器不丢单。

### 2. 推到 GitHub

```bash
cd D:\smart-appointment
git init -b main
git add .
git commit -m "feat: 三角洲护航约局与咨询 Agent"
git remote add origin git@github.com:wjhwjh12315-jpg/-agent-.git
git push -u origin main
```

提交前确认 `.env` 没被带上（`.gitignore` 已排除，可 `git status` 核对）。
**如果曾经提交过 `.env`，要把它从历史里清掉再 push**：

```bash
git rm --cached .env
git commit -m "chore: 移除本地环境文件"
```

### 3. Actions 会自动跑什么

| 工作流 | 触发 | 做什么 |
|---|---|---|
| `ci.yml` | push 到 main/develop、PR | **lint**（ruff 语法级）→ **test**（py3.11 + 3.12 双版本跑 381 项测试 + EDD 门禁）→ **smoke**（真起服务打 `/healthz`、首页、护航员、报价）→ **docker build**（只构建不推送） |
| `release.yml` | 打 `v*` tag、手动 | 构建镜像并推送到 **GHCR**，自动打 `v1.2.3` / `1.2` / `latest` 等标签 |
| `deploy.yml` | 手动（workflow_dispatch） | SSH 到服务器 `pull` + `up -d`，再打一次 `/healthz` |

发版流程：

```bash
git tag v1.0.0
git push origin v1.0.0        # 触发 release.yml，镜像推到 ghcr.io/wjhwjh12315-jpg/delta-escort-ai-agent:v1.0.0
```

然后在 Actions 页面手动跑 **Deploy**，填 `v1.0.0` 即可上线。

### 4. 需要配置的 Secrets（只有 Deploy 需要）

`Settings → Secrets and variables → Actions`：

| Secret | 用途 |
|---|---|
| `DEPLOY_HOST` | 服务器地址 |
| `DEPLOY_USER` | SSH 用户名 |
| `DEPLOY_SSH_KEY` | 私钥（公钥放服务器 `~/.ssh/authorized_keys`） |
| `DEPLOY_PATH` | 服务器上 `docker-compose.server.yml` 所在目录 |

服务器上还需要：装 Docker、`docker login ghcr.io`（镜像若为私有）、把 `.env` 和 `data/` 放好。

CI / Release 不需要任何自定义 secret —— `GITHUB_TOKEN` 由 Actions 自动提供。

### 5. 建议顺手做的两件事

- **保护 main 分支**：`Settings → Branches → Add rule`，勾选 *Require status checks to pass*，
  选上 `Test (py3.12)` 和 `Lint`。这样测试不过就合不进去。
- **限制 Actions 权限**：`Settings → Actions → General` 选 *Read and write permissions*
  （推送 GHCR 需要），其余仓库保持只读。

### 6. 常见坑

| 现象 | 原因 / 处理 |
|---|---|
| CI 里测试红了但本地绿 | 本地 `.env` 给了模型 Key、跑到了真实接口。CI 无 `.env`，测试自带假模型，本地也应能离线通过 |
| GHCR push 401 | `github.repository` 里 owner 是大写会被拒；`metadata-action` 已自动转小写，手写时注意 |
| Deploy 连不上 | 服务器安全组没放 22；或 `ssh-keyscan` 因内网地址失败，可改用固定的 `known_hosts` |
| 容器起来但 `/healthz` 报错 | 多半是 `data/` 目录权限（容器内以 `appuser` 运行，挂载目录需可写） |
| Windows 提交后脚本换行报错 | 已在 `.gitattributes` 里锁定 `*.ps1`/`*.bat` 为 CRLF、`*.sh` 为 LF |

---

## 主要页面

| 路径 | 页面 |
|---|---|
| `/` | 约局台：流式聊天 + 报价试算 + 今日在岗 + 最近订单（会话与聊天记录持久化，切页面不丢） |
| `/escorts` | 护航员卡片（档位 / 模式 / 地图 / 可带人数 / 是否接上号） |
| `/schedule` | 今日档期（占用段 + 席位数） |
| `/orders` | 订单看板（GMV、状态分布、派单 / 开局 / 完成 / 售后） |
| `/knowledge` | 知识库管理（分类检索、增删改） |
| `/customer` | 客户画像（偏好标签、行为流水、召回） |

---

## 后续规划

- **战绩复盘**：订单结束后自动生成复盘，复购性价比最高的功能
- **产能看板**：利用率、准时率、差评归因，支撑定价与排班
- **语音房适配**：复用同一套知识库与路由，把文字问答扩到实时语音
- **多工作室结算**：分账与权限隔离
- **生产化**：登录与四类角色权限、Docker 部署、云数据库、结构化日志
