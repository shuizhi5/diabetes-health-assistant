"""
LangGraph Agent 工作流编排（v2）

结构：
  classify（意图识别 + 高风险关键词检测）
    ├─ 高风险 ──────────────► emergency ──► END
    ├─ blood_sugar ────────► blood_sugar_node ─┐
    ├─ diet_query ─────────► diet_node ────────┤
    ├─ medication_query ───► medication_node ──┤
    └─ health_query ───────► health_node ──────┘
                                               ▼
                                    agent（LLM + Function Calling 工具，多轮 tool loop）
                                               ▼
                                         risk_assessment ──► END

- 状态用 LangGraph Checkpointer（langgraph-checkpoint-mysql / aiomysql）按
  thread_id=patient-{id} 持久化，实现跨轮次、跨进程的对话记忆；
- 上下文过长时做「历史摘要 + 窗口截断」，压掉最早的消息；
- 工具调用带超时 / 重试 / 失败降级。
"""
import asyncio
import os
import re
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.mysql.aio import AIOMySQLSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.config import DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME
from app.core.diet_advisor import diet_advisor
from app.core.health_analyzer import health_analyzer
from app.core.rag_engine import rag_engine
from app.models.medication import Medication
from app.models.patient import Patient

# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------
_llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL"),
    openai_api_key=os.getenv("LLM_API_KEY"),
    openai_api_base=os.getenv("LLM_BASE_URL"),
    temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
    max_tokens=int(float(os.getenv("LLM_MAX_TOKENS", "4096"))),
)

KEEP_RECENT = 6
MAX_TOOL_ROUNDS = 3
TOOL_TIMEOUT = 8.0
TOOL_RETRIES = 2

HIGH_RISK_KEYWORDS = (
    "胸痛", "胸闷", "昏迷", "意识不清", "意识模糊", "抽搐", "呼吸困难",
    "呕血", "黑便", "酮症", "烂苹果", "晕倒", "昏厥", "剧烈头痛",
)

EMERGENCY_REPLY = (
    "⚠️ 您描述的症状可能属于急性风险，建议立即前往医院急诊或拨打 120。\n"
    "在等待救援期间：保持安静休息、不要自行加药或停药；如意识清醒可少量饮水；"
    "若出现意识障碍、呼吸困难，请家属立即陪同就医。"
)


def _detect_high_risk(msg: str) -> bool:
    """规则兜底：危险症状关键词 + 极端血糖数值。"""
    m = (msg or "").lower()
    if any(k in m for k in HIGH_RISK_KEYWORDS):
        return True
    for num in re.findall(r"\d+(?:\.\d+)?", m):
        v = float(num)
        if 16.7 < v < 40 or 0 < v < 2.8:
            return True
    return False


# --------------------------------------------------------------------------
# Function Calling 工具（Pydantic 参数校验）
# --------------------------------------------------------------------------
class PatientArgs(BaseModel):
    patient_id: int = Field(description="患者 ID")


class BloodSugarArgs(BaseModel):
    patient_id: int = Field(description="患者 ID")
    days: int = Field(default=7, description="统计最近多少天的血糖记录")


class GuideArgs(BaseModel):
    query: str = Field(description="要检索的医学知识问题")
    category: Optional[str] = Field(default=None, description="知识分类：血糖管理/饮食管理/运动管理/用药管理")


async def _tool_patient_profile(patient_id: int) -> str:
    """查询患者基础档案：姓名、年龄、性别、糖尿病类型、BMI、病史、过敏史。"""
    p = await Patient.get_or_none(id=patient_id)
    if not p:
        return "未找到该患者档案"
    return (f"姓名:{p.name} 年龄:{p.age} 性别:{p.gender} 类型:{p.diabetes_type} "
            f"BMI:{p.bmi} 病史:{p.medical_history or '无'} 过敏:{p.allergies or '无'}")


async def _tool_blood_sugar(patient_id: int, days: int = 7) -> str:
    """查询患者最近 N 天的血糖记录与统计（平均值、最高/最低、达标率、趋势、风险等级）。"""
    a = await health_analyzer.analyze_blood_sugar(patient_id, days=days)
    if a.get("error"):
        return f"暂无血糖数据（近{days}天）"
    return (f"近{a['period_days']}天共{a['record_count']}条记录：平均{a['avg']}，"
            f"最低{a['min']}，最高{a['max']}，达标率{a['time_in_range']}%，"
            f"趋势{a['trend']}，风险等级{a['risk_level']}")


async def _tool_search_guide(query: str, category: Optional[str] = None) -> str:
    """检索糖尿病医学知识库（指南/饮食/运动/用药），返回带来源的参考片段。"""
    return rag_engine.retrieve(query=query, category=category)


TOOLS: List[StructuredTool] = [
    StructuredTool.from_function(coroutine=_tool_patient_profile, name="get_patient_profile",
                                 description="查询患者基础档案", args_schema=PatientArgs),
    StructuredTool.from_function(coroutine=_tool_blood_sugar, name="get_blood_sugar_stats",
                                 description="查询患者最近 N 天的血糖记录与统计", args_schema=BloodSugarArgs),
    StructuredTool.from_function(coroutine=_tool_search_guide, name="search_health_guide",
                                 description="检索糖尿病医学知识库", args_schema=GuideArgs),
]
TOOL_MAP = {t.name: t for t in TOOLS}
_llm_with_tools = _llm.bind_tools(TOOLS)


async def _exec_tool(name: str, args: Dict[str, Any]) -> str:
    """执行工具：带超时 + 指数退避重试 + 失败降级（返回兜底文案而不是抛错）。"""
    tool = TOOL_MAP.get(name)
    if tool is None:
        return f"未知工具：{name}"

    last_err: Exception | None = None
    for attempt in range(TOOL_RETRIES + 1):
        try:
            res = await asyncio.wait_for(tool.ainvoke(args or {}), timeout=TOOL_TIMEOUT)
            return res if isinstance(res, str) else str(res)
        except Exception as e:  # noqa: BLE001
            last_err = e
            await asyncio.sleep(0.4 * (attempt + 1))
    return f"[工具暂不可用，已降级] {name} 调用失败：{last_err}"


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    patient_id: int
    input_type: str
    user_message: str
    patient_context: str
    blood_sugar_data: Optional[Dict]
    rag_context: str
    recommendations: str
    risk_level: str
    response: str
    high_risk: bool
    tool_log: List[str]
    prompt_tokens: int
    history_summary: str
    messages: Annotated[List[Any], add_messages]


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------
async def classify_input(state: AgentState) -> AgentState:
    """意图识别 + 高风险检测"""
    message = (state.get("user_message") or "").lower().strip()
    if any(k in message for k in ["血糖", "mmol", "测量", "记录血糖", "空腹糖"]):
        input_type = "blood_sugar"
    elif any(k in message for k in ["饮食", "吃", "食物", "食谱", "营养", "能吃什么"]):
        input_type = "diet_query"
    elif any(k in message for k in ["用药", "药", "胰岛素", "打针", "二甲双胍"]):
        input_type = "medication_query"
    else:
        input_type = "health_query"
    state["input_type"] = input_type
    state["high_risk"] = _detect_high_risk(state.get("user_message", ""))
    return state


async def emergency_node(state: AgentState) -> AgentState:
    """高风险：跳过 LLM，直接给出安全响应 + 就医指引"""
    state["response"] = EMERGENCY_REPLY
    state["risk_level"] = "高风险"
    state["recommendations"] = EMERGENCY_REPLY
    return state


async def blood_sugar_node(state: AgentState) -> AgentState:
    pid = state["patient_id"]
    state["patient_context"] = await _exec_tool("get_patient_profile", {"patient_id": pid})
    state["blood_sugar_data"] = await health_analyzer.analyze_blood_sugar(pid, days=7)
    state["rag_context"] = await _exec_tool("search_health_guide",
                                             {"query": state["user_message"], "category": "血糖管理"})
    return state


async def diet_node(state: AgentState) -> AgentState:
    pid = state["patient_id"]
    state["patient_context"] = await _exec_tool("get_patient_profile", {"patient_id": pid})
    state["rag_context"] = await _exec_tool("search_health_guide",
                                             {"query": state["user_message"], "category": "饮食管理"})
    return state


async def medication_node(state: AgentState) -> AgentState:
    pid = state["patient_id"]
    state["patient_context"] = await _exec_tool("get_patient_profile", {"patient_id": pid})
    meds = await Medication.filter(patient_id=pid, is_active=True).all()
    lines = [f"- {m.drug_name} {m.dosage} {m.frequency or ''} {m.timing or ''}".strip() for m in meds]
    guide = await _exec_tool("search_health_guide",
                             {"query": state["user_message"], "category": "用药管理"})
    state["rag_context"] = ("当前在用药物：\n" + "\n".join(lines) + "\n\n" if lines else "") + guide
    return state


async def health_node(state: AgentState) -> AgentState:
    pid = state["patient_id"]
    state["patient_context"] = await _exec_tool("get_patient_profile", {"patient_id": pid})
    state["rag_context"] = await _exec_tool("search_health_guide", {"query": state["user_message"]})
    return state


SYSTEM_PROMPT = """你是糖尿病健康管理 AI 助手，面向慢性病患者提供个性化健康建议。
要求：
1. 结合患者档案、血糖数据与检索到的医学知识回答，给出「状况分析 / 可执行建议 / 注意事项」三部分。
2. 语气温和、简洁实用；涉及用药调整、诊断等超出能力边界的请求，明确提示咨询医生。
3. 需要数据时调用工具（患者档案、血糖记录、医学知识库），不要编造数值。"""


async def _summarize(messages: List[Any], prev: str) -> str:
    """把超出窗口的历史消息压成 120 字以内摘要"""
    text = "\n".join(f"{getattr(m, 'type', 'msg')}: {(getattr(m, 'content', '') or '')[:400]}" for m in messages)
    if prev:
        text = f"[已有摘要] {prev}\n{text}"
    resp = await _llm.ainvoke([
        SystemMessage(content="把以下医患对话压缩成不超过120字的中文摘要，保留关键病情信息、用户偏好与待办建议。"),
        HumanMessage(content=text[:6000]),
    ])
    return (resp.content or "")[:400]


async def agent_node(state: AgentState) -> AgentState:
    """LLM 节点：消息窗口截断 + 历史摘要 + Function Calling 多轮 tool loop"""
    msgs: List[Any] = list(state.get("messages") or [])
    history_summary = ""

    if len(msgs) > KEEP_RECENT:
        old, recent = msgs[:-KEEP_RECENT], msgs[-KEEP_RECENT:]
        history_summary = await _summarize(old, state.get("history_summary", "") or "")
        state["history_summary"] = history_summary
    else:
        recent = msgs

    system_content = SYSTEM_PROMPT
    if state.get("patient_context"):
        system_content += f"\n\n## 患者档案\n{state['patient_context']}"
    if state.get("rag_context"):
        system_content += f"\n\n## 检索到的医学知识\n{state['rag_context']}"
    if history_summary:
        system_content += f"\n\n## 历史对话摘要\n{history_summary}"

    prompt: List[Any] = [SystemMessage(content=system_content)] + recent

    ai = await _llm_with_tools.ainvoke(prompt)
    tokens = (getattr(ai, "usage_metadata", None) or {}).get("input_tokens") or 0
    tool_log: List[str] = []

    for _ in range(MAX_TOOL_ROUNDS):
        calls = getattr(ai, "tool_calls", None) or []
        if not calls:
            break
        prompt.append(ai)
        for c in calls:
            name = c.get("name") if isinstance(c, dict) else getattr(c, "name", "")
            args = c.get("args") if isinstance(c, dict) else getattr(c, "args", {})
            cid = (c.get("id") if isinstance(c, dict) else getattr(c, "id", "")) or "call"
            result = await _exec_tool(name, args or {})
            tool_log.append(f"{name}({args})")
            prompt.append(ToolMessage(content=result, tool_call_id=cid))
        ai = await _llm_with_tools.ainvoke(prompt)
        tokens += (getattr(ai, "usage_metadata", None) or {}).get("input_tokens") or 0

    state["recommendations"] = ai.content or ""
    state["tool_log"] = tool_log
    state["prompt_tokens"] = tokens
    return state


async def risk_assessment(state: AgentState) -> AgentState:
    """风险评估节点：根据血糖统计的 risk_level 在回复末尾追加风险警告"""
    bg_data = state.get("blood_sugar_data") or {}
    risk_level = bg_data.get("risk_level") or "低风险"
    state["risk_level"] = risk_level
    warning = ""
    if risk_level == "高风险":
        warning = "\n\n⚠️ **高风险警告**：您的血糖控制不理想，建议尽快联系主治医生调整治疗方案。"
    elif risk_level == "中风险":
        warning = "\n\n⚡ **提醒**：近期血糖波动较大，请注意饮食和用药规律。"
    state["response"] = (state.get("recommendations", "") or "") + warning
    return state


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------
def _route_by_intent(state: AgentState) -> str:
    if state.get("high_risk"):
        return "emergency"
    return {
        "blood_sugar": "blood_sugar",
        "diet_query": "diet",
        "medication_query": "medication",
    }.get(state.get("input_type", ""), "health")


def create_agent_workflow(checkpointer=None):
    wf = StateGraph(AgentState)
    wf.add_node("classify", classify_input)
    wf.add_node("emergency", emergency_node)
    wf.add_node("blood_sugar", blood_sugar_node)
    wf.add_node("diet", diet_node)
    wf.add_node("medication", medication_node)
    wf.add_node("health", health_node)
    wf.add_node("agent", agent_node)
    wf.add_node("assess_risk", risk_assessment)

    wf.set_entry_point("classify")
    wf.add_conditional_edges("classify", _route_by_intent, {
        "emergency": "emergency",
        "blood_sugar": "blood_sugar",
        "diet": "diet",
        "medication": "medication",
        "health": "health",
    })
    for node in ("blood_sugar", "diet", "medication", "health"):
        wf.add_edge(node, "agent")
    wf.add_edge("agent", "assess_risk")
    wf.add_edge("assess_risk", END)
    wf.add_edge("emergency", END)
    return wf.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------
# Checkpointer（MySQL）与对外接口
# --------------------------------------------------------------------------
_app = None
_saver = None
_conn = None
_lock = asyncio.Lock()


async def _get_app():
    global _app, _saver, _conn
    if _app is None:
        async with _lock:
            if _app is None:
                import aiomysql
                _conn = await aiomysql.connect(
                    host=DB_HOST, port=int(DB_PORT), user=DB_USER,
                    password=DB_PASSWORD, db=DB_NAME, charset="utf8mb4", autocommit=True,
                )
                _saver = AIOMySQLSaver(conn=_conn)
                await _saver.setup()
                _app = create_agent_workflow(checkpointer=_saver)
    return _app


async def run_agent(patient_id: int, user_message: str) -> Dict:
    """对外服务：接收患者ID和用户消息，调用完整工作流并返回结果"""
    app = await _get_app()
    config = {"configurable": {"thread_id": f"patient-{patient_id}"}}
    initial: AgentState = {
        "patient_id": patient_id,
        "user_message": user_message,
        "input_type": "",
        "patient_context": "",
        "blood_sugar_data": None,
        "rag_context": "",
        "recommendations": "",
        "risk_level": "",
        "response": "",
        "high_risk": False,
        "messages": [HumanMessage(content=user_message)],
    }
    result = await app.ainvoke(initial, config=config)
    return {
        "response": result.get("response") or "",
        "risk_level": result.get("risk_level") or "",
        "input_type": result.get("input_type") or "",
        "blood_sugar_data": result.get("blood_sugar_data"),
        "tool_log": result.get("tool_log") or [],
        "prompt_tokens": result.get("prompt_tokens") or 0,
    }
