# 安康智慧健康管理平台

基于 **LLM + Agent + RAG + LangGraph** 的智能慢性病管理系统，面向糖尿病患者提供 7×24 小时健康监测、饮食指导、用药管理、运动规划及 AI 健康咨询。

## 功能

- 患者档案 / 血糖记录 / 饮食记录 / 用药 / 运动 / 健康报告
- AI 健康对话：LangGraph 工作流 + Function Calling 工具 + 多轮记忆
- 高风险识别：命中危险症状或极端血糖值 → 跳过 LLM 直接返回就医指引

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | Python 3.12 · FastAPI · Tortoise ORM（asyncmy）· MySQL 8 |
| Agent | LangGraph（StateGraph / 条件路由）· LangChain · Function Calling · Pydantic |
| RAG | Chroma · sentence-transformers（paraphrase-multilingual-MiniLM-L12-v2） |
| 记忆 | **langgraph-checkpoint-mysql**（MySQL Checkpointer，thread_id = patient-{id}） |
| 前端 | Vue 3 + Vite + TypeScript（`frontend/`） |

## Agent 工作流（`app/core/langgraph_agent.py`）

```
classify（意图识别 + 高风险检测）
   ├─ 高风险 ............ emergency（跳过 LLM → 120 就医指引，~0.1s）
   ├─ blood_sugar ....... 血糖分析分支
   ├─ diet_query ........ 饮食建议分支
   ├─ medication_query .. 用药查询分支
   └─ health_query ...... 健康问答分支
                ↓
            agent（LLM + Function Calling 多轮 tool loop）
                ↓
            assess_risk（血糖风险等级 → 追加警示）→ END
```

**3 个工具**（Pydantic 参数校验，8s 超时 + 2 次重试 + 失败降级）
- `get_patient_profile` — 患者档案
- `get_blood_sugar_stats` — 近 N 天血糖统计
- `search_health_guide` — 医学知识库检索（RAG）

**上下文管理**：历史消息摘要 + 窗口截断（保留最近 6 条）
- 24 轮对话测试：平均输入 Token 538.9 → 471.8（**-12.5%**），第 24 轮 699 → 492（**-29.6%**）

## 快速开始

```bash
# 1) 建库并导入数据
mysql -uroot -p -e "CREATE DATABASE diabetes CHARACTER SET utf8mb4;"
mysql -uroot -p diabetes < diabetes.sql

# 2) 后端
cd diabetes_assistant
cp .env.example .env        # 填 LLM_API_KEY 等
uv sync
uv run uvicorn main:app --reload --port 8000

# 3) 前端
cd ../frontend && npm i && npm run dev
```

主要接口（`/docs` 可看全部 28 个）：
`/api/patients` · `/api/blood-sugar` · `/api/diet` · `/api/medication` · `/api/exercise` · `/api/reports` · `/api/chat/message` · `/api/chat/history/{patient_id}`

## 目录结构

```
diabetes_assistant/
  app/
    core/      # langgraph_agent（工作流/工具/checkpointer）· rag_engine · knowledge_base · vector_store · health_analyzer · diet_advisor
    routers/   # patient / blood_sugar / diet / medication / exercise / health_report / chat
    models/    # Tortoise ORM 模型
    schemas/   # Pydantic 请求/响应模型
  scripts/     # eval_context（Token 压缩评测）
  data/chroma_db/   # 本地向量库（不入库）
  main.py
frontend/      # Vue 3 + TS 前端
diabetes.sql   # 示例数据（5 名患者 + 记录）
```

## 说明

- `.env` 不入库，请按 `.env.example` 配置；`HF_TOKEN` 可留空（匿名下载模型）。
- 首次启动会加载 embedding 模型（约 470MB，缓存在 `~/.cache/huggingface`）。
- 旧版线性工作流保留在 `app/core/langgraph_agent_legacy.py` 供对比。
- 项目仅用于学习演示，不构成医疗建议。
