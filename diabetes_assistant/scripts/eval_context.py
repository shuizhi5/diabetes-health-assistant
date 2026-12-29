"""上下文压缩评测：对比「全量历史」与「摘要 + 窗口截断」的 prompt token 消耗。

流程：对患者 2 连续发 8 轮问题 → 每轮用 tiktoken 计算两种策略的 prompt token 数
（同一份 system + 患者上下文 + RAG 上下文，只是历史部分不同）→ 统计降幅。
输出：data/context_eval.json
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.messages import SystemMessage  # noqa: E402
import tiktoken  # noqa: E402
from tortoise import Tortoise  # noqa: E402

_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(msgs):
    n = 3
    for m in msgs:
        n += len(_ENC.encode(getattr(m, "content", "") or "")) + 4
    return n


from app.config import TORTOISE_ORM  # noqa: E402
from app.core.langgraph_agent import (  # noqa: E402
    KEEP_RECENT, SYSTEM_PROMPT, _get_app, _llm, run_agent,
)

TURNS = [
    "我这两天血糖老是偏高，空腹 8.5 左右",
    "那主食是不是要少吃点？",
    "我早上一般吃两个包子一杯豆浆，这样行吗？",
    "二甲双胍我都是饭后吃的，对不对？",
    "我最近晚上散步 20 分钟够不够？",
    "运动完有点头晕，这是低血糖吗？",
    "那运动前后要测血糖吗？",
    "我这种情况需不需要去医院调整用药？",
    "我能不能喝点酒？",
    "水果是不是都不能吃了？",
    "我每天应该喝多少水？",
    "睡眠不好会影响血糖吗？",
    "我最近体重掉了几斤，正常吗？",
    "我需要每天测几次血糖？",
    "糖化血红蛋白多久查一次？",
    "我能吃米饭吗？",
    "我早上能喝粥吗？",
    "无糖饼干可以多吃吗？",
    "我可以用蜂蜜代替白糖吗？",
    "我平时能喝饮料吗？",
    "晚上饿了可以加餐吗？",
    "我吃二甲双胍后肚子不舒服正常吗？",
    "我需要打胰岛素吗？",
    "我该多久复查一次？",
]


async def main():
    await Tortoise.init(config=TORTOISE_ORM)
    app = await _get_app()
    cfg = {"configurable": {"thread_id": "patient-5"}}

    rows = []
    for i, q in enumerate(TURNS, 1):
        await run_agent(5, q)
        st = await app.aget_state(cfg)
        v = st.values
        msgs = v.get("messages", [])

        # 新策略：摘要 + 最近 KEEP_RECENT 条
        new_msgs = [SystemMessage(content=SYSTEM_PROMPT + (v.get("history_summary") or ""))] + msgs[-KEEP_RECENT:]
        new_tokens = count_tokens(new_msgs)
        # 基线：全量历史（不截断、不摘要）
        base_msgs = [SystemMessage(content=SYSTEM_PROMPT)] + msgs
        base_tokens = count_tokens(base_msgs)

        rows.append({"turn": i, "n_messages": len(msgs), "baseline_tokens": base_tokens,
                     "new_tokens": new_tokens, "api_prompt_tokens": v.get("prompt_tokens", 0),
                     "has_summary": bool(v.get("history_summary"))})
        print(f"turn {i}: msgs={len(msgs)} base={base_tokens} new={new_tokens} "
              f"api={v.get('prompt_tokens', 0)} summary={bool(v.get('history_summary'))}", flush=True)

    # 只统计触发窗口截断之后的轮次（len(messages) > KEEP_RECENT）
    trig = [r for r in rows if r["n_messages"] > KEEP_RECENT]
    if trig:
        b = sum(r["baseline_tokens"] for r in trig) / len(trig)
        n = sum(r["new_tokens"] for r in trig) / len(trig)
        reduction = round((1 - n / b) * 100, 1)
    else:
        b = n = reduction = 0

    out = {"keep_recent": KEEP_RECENT, "turns": rows,
           "after_truncation_avg_baseline": round(b, 1),
           "after_truncation_avg_new": round(n, 1),
           "token_reduction_pct": reduction}
    (ROOT / "data" / "context_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("after_truncation_avg_baseline", "after_truncation_avg_new", "token_reduction_pct")}, ensure_ascii=False))
    await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
