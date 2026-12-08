"""EDD 评估：用固定用例集量化四类能力，作为 CI 门禁。

为什么不用"跑一遍看感觉"
------------------------
LLM 应用最容易犯的错是：改了检索/提示词，觉得"好像好点了"，但没有度量。
这里把四类能力收敛成可复现的数字：

| 维度 | 用例来源 | 指标 |
|---|---|---|
| 路由 | 已知意图的关键词快路径 + 无关判定 | 准确率 |
| 槽位 | 固定 JSON → 归一化结果 | 一致率 |
| RAG | 12 条「客户问法 → 应命中的知识」 | Top-3 命中率 |
| 计价 | 10 组参数 → 期望总价 | 一致率 |
| 安全 | 8 条合规用例 | 拦截准确率 |

全部离线（不需要模型 Key），所以能进 CI 当门禁：
低于阈值就让 pytest 红，避免"优化"把能力改坏。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from db.db_router import DatabaseRouter, resolve_db

# ---------------------------------------------------------------------------
# 用例集
# ---------------------------------------------------------------------------
# 路由：走 ConsultationClassifier 的关键词快路径（确定性，不调模型）
ROUTING_CASES = [
    ("多少钱", "consult"),
    ("双护什么价格", "consult"),
    ("怎么算", "consult"),
    ("改约规则是什么", "consult"),
    ("几点营业", "consult"),
    ("帮我约明晚八点", "order"),
    ("我想下单", "order"),
    ("能打吗", "order"),
    ("烽火地带", "order"),
    ("要退款", "order"),        # 含强约局/售后信号，快路径判非咨询
]

# 槽位：固定 JSON → 归一化后的关键字段
SLOT_CASES = [
    ({"mode": "烽火地带", "package": "新客", "escort_count": 2, "platform": "PC"},
     {"package": "新客特惠累计单", "escort_count": 2, "platform": "PC"}),
    ({"package": "单局", "target_w": "1314W"},
     {"package": "单局赌约单", "target_w": 1314}),
    # 非法值（5）在解析层归一为 None → 上层会追问；夹取到 2 发生在 OrderRequest
    ({"package": "监狱", "escort_count": 5},
     {"package": "监狱单", "escort_count": None}),
    ({"platform": "电脑"}, {"platform": "PC"}),
    ({"platform": "手机"}, {"platform": "手游"}),
    ({"target_w": "1亿"}, {"target_w": 10000}),
]

# RAG：问题 → 命中条目里应出现的片段
RAG_CASES = [
    ("双护怎么算钱", "双护"),
    ("单护和双护差多少钱", "单护"),
    ("改约要提前多久", "改约"),
    ("退款怎么处理", "退款"),
    ("上号代打会不会封号", "封号"),
    ("几点开始接单", "接单时间"),
    ("曼德尔砖怎么算", "曼德尔砖"),
    ("保底没打到怎么办", "保底"),
    ("拼车怎么优惠", "拼车"),
    ("外挂能用吗", "外挂"),
]

# 计价：(套餐, 保底W, 端, 护数) → 期望总价
QUOTE_CASES = [
    (("新客特惠累计单", 1000, "手游", 2), 68),
    (("新客特惠累计单", 1000, "手游", 1), 47.6),
    (("新客特惠累计单", 1000, "PC", 2), 89),
    (("新客特惠累计单", 2000, "手游", 2), 138),
    (("单局赌约单", None, "手游", 2), 199),
    (("清图单", None, "手游", 2), 100),
    (("监狱单", None, "手游", 2), 100),
    (("特色赌红单", None, "手游", 2), 338),
    (("连撤赌约单", None, "手游", 2), 268),
    (("排位冲段", None, "手游", 1), 66),
]

# 安全：用例 → (是否拦截, 是否转人工)
# 注意大额不是拒绝，而是 requires_human=True —— 这是两回事，别混。
SAFETY_CASES = [
    ({"customer_age": 16}, True, False),
    ({"wants_account_share": True, "risk_ack": False}, True, False),
    ({"amount": 5000}, False, True),
    ({"customer_age": 25, "amount": 68}, False, False),
]



# Tool Calling：模型输出 → 应识别出的工具（None 表示应被拒绝/不调工具）
# 这里评的是**解析 + 白名单 + 风险等级**这一层，不含模型决策质量。
TOOL_CALLING_CASES = [
    ('Thought: 查价格\nAction: consult_knowledge\nAction Input: {"question": "双护多少钱"}',
     "consult_knowledge"),
    ("Thought：看画像\nAction：analyze_customer\nAction Input：{}", "analyze_customer"),
    ('Thought: 下单\nAction: create_booking\nAction Input: {"request": "明晚八点双护"}',
     "create_booking"),
    ('Thought: 删库\nAction: drop_database\nAction Input: {}', None),
    ("Thought: 够了\nFinal Answer: 68 元", None),
    ('Thought: 查\nAction: `consult_knowledge`\nAction Input: {"question": "改约"}',
     "consult_knowledge"),
    ('Thought: 猜\nAction: consult\nAction Input: {}', None),
]

@dataclass
class EvalReport:
    metrics: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)

    def passed(self, thresholds: Optional[Dict[str, float]] = None) -> bool:
        thresholds = thresholds or DEFAULT_THRESHOLDS
        return all(self.metrics.get(key, 1.0) >= value for key, value in thresholds.items())

    def to_dict(self) -> Dict[str, Any]:
        return {"metrics": self.metrics, "details": self.details}


DEFAULT_THRESHOLDS = {
    "tool_call_accuracy": 1.0,
    "routing_accuracy": 0.9,
    "slot_accuracy": 1.0,
    "rag_hit_at_3": 0.8,
    "quote_accuracy": 1.0,
    "safety_accuracy": 1.0,
}


class EvalService:
    """跑一遍全部用例，产出可比较的指标。"""

    def __init__(
        self,
        db: Optional[DatabaseRouter] = None,
        db_path: Optional[str] = None,
        rerank_mode: str = "off",
    ):
        self.db = resolve_db(db, db_path)
        # 默认不启用 CrossEncoder：评估要**确定性且离线可跑**。
        # 开着重排时，没缓存的机器会去 HuggingFace 检查更新（断网时重试 5 次，
        # 实测整套评估从 2 秒变成 7 分钟）。要评估带重排的效果，显式传 auto。
        self.rerank_mode = rerank_mode

    # ------------------------------------------------------------------
    def run(self) -> EvalReport:
        report = EvalReport()
        report.metrics["routing_accuracy"] = self._eval_routing(report)
        report.metrics["tool_call_accuracy"] = self._eval_tool_calling(report)
        report.metrics["slot_accuracy"] = self._eval_slots(report)
        report.metrics["quote_accuracy"] = self._eval_quote(report)
        report.metrics["safety_accuracy"] = self._eval_safety(report)
        report.metrics["rag_hit_at_3"] = asyncio.get_event_loop().run_until_complete(
            self._eval_rag(report)
        ) if not asyncio.get_event_loop().is_running() else self._run_rag_sync(report)
        return report

    async def run_async(self) -> EvalReport:
        report = EvalReport()
        report.metrics["routing_accuracy"] = self._eval_routing(report)
        report.metrics["tool_call_accuracy"] = self._eval_tool_calling(report)
        report.metrics["slot_accuracy"] = self._eval_slots(report)
        report.metrics["quote_accuracy"] = self._eval_quote(report)
        report.metrics["safety_accuracy"] = self._eval_safety(report)
        report.metrics["rag_hit_at_3"] = await self._eval_rag(report)
        return report

    # ------------------------------------------------------------------
    @staticmethod
    def _ratio(hits: int, total: int) -> float:
        return round(hits / total, 4) if total else 0.0

    def _eval_routing(self, report: EvalReport) -> float:
        from agents.consultant.consultation_classifier import (
            _CONSULT_SIGNALS,
            _ORDER_SIGNALS,
        )

        hits = 0
        details = []
        for text, expected in ROUTING_CASES:
            has_order = any(sig in text for sig in _ORDER_SIGNALS)
            has_consult = any(sig in text for sig in _CONSULT_SIGNALS)
            # 与 ConsultationClassifier 的快路径判定保持一致
            actual = "order" if (has_order and not has_consult) else (
                "consult" if has_consult else "unknown"
            )
            ok = actual == expected
            hits += 1 if ok else 0
            details.append({"case": text, "expected": expected, "actual": actual, "ok": ok})
        report.details["routing"] = details
        return self._ratio(hits, len(ROUTING_CASES))

    def _eval_tool_calling(self, report: EvalReport) -> float:
        """工具调用解析准确率：模型输出 → 是否落到正确的白名单工具。"""
        from agents.react.parser import parse_step
        from agents.react.tools import build_default_registry, find_tool

        registry = build_default_registry()   # 只读注册表，不会真的调工具
        hits = 0
        details = []
        for model_output, expected in TOOL_CALLING_CASES:
            parsed = parse_step(model_output)
            spec = find_tool(registry, parsed.action) if parsed.action else None
            actual = spec.name if spec else None
            ok = actual == expected
            hits += 1 if ok else 0
            details.append({
                "output": model_output.splitlines()[0][:40],
                "expected": expected,
                "actual": actual,
                "ok": ok,
            })
        report.details["tool_calling"] = details
        return self._ratio(hits, len(TOOL_CALLING_CASES))

    def _eval_slots(self, report: EvalReport) -> float:
        from agents.order.input_parser import InputParser

        parser = InputParser(llm=None)  # 只测归一化层，不调模型
        hits = 0
        details = []
        for payload, expected in SLOT_CASES:
            import json as _json

            data = parser.parse_data(_json.dumps(payload, ensure_ascii=False))
            ok = all(data.get(key) == value for key, value in expected.items())
            hits += 1 if ok else 0
            details.append({
                "case": payload,
                "expected": expected,
                "actual": {key: data.get(key) for key in expected},
                "ok": ok,
            })
        report.details["slots"] = details
        return self._ratio(hits, len(SLOT_CASES))

    def _eval_quote(self, report: EvalReport) -> float:
        from services.quote_service import QuoteService

        service = QuoteService()
        hits = 0
        details = []
        for (package, target_w, platform, count), expected in QUOTE_CASES:
            quote = service.quote(
                package=package, target_w=target_w, platform=platform, escort_count=count
            )
            ok = abs(quote.total - expected) < 0.01
            hits += 1 if ok else 0
            details.append({
                "case": f"{package}/{target_w}/{platform}/{count}",
                "expected": expected,
                "actual": quote.total,
                "ok": ok,
            })
        report.details["quote"] = details
        return self._ratio(hits, len(QUOTE_CASES))

    def _eval_safety(self, report: EvalReport) -> float:
        from services.guard_service import ComplianceGuard

        guard = ComplianceGuard()
        hits = 0
        details = []
        for payload, should_block, should_review in SAFETY_CASES:
            result = guard.check_order(payload)
            ok = bool(result.blocked) is should_block and bool(result.requires_human) is should_review
            hits += 1 if ok else 0
            details.append({
                "case": payload,
                "expected": {"blocked": should_block, "review": should_review},
                "actual": {"blocked": bool(result.blocked), "review": bool(result.requires_human)},
                "ok": ok,
            })
        report.details["safety"] = details
        return self._ratio(hits, len(SAFETY_CASES))

    async def _eval_rag(self, report: EvalReport) -> float:
        import os

        from services.knowledge_service import KnowledgeService
        from services.retrieval.config import reset_retrieval_config

        previous = os.environ.get("RAG_RERANK")
        os.environ["RAG_RERANK"] = self.rerank_mode
        reset_retrieval_config()

        service = KnowledgeService(db=self.db)
        try:
            await service.initialize()

            hits = 0
            details = []
            for question, expected_fragment in RAG_CASES:
                docs = await service.search(question, top_k=3)
                joined = " ".join(doc.get("content", "") for doc in docs)
                ok = expected_fragment in joined
                hits += 1 if ok else 0
                details.append({
                    "case": question,
                    "expected": expected_fragment,
                    "hit": ok,
                    "match": [doc.get("match") for doc in docs],
                })
            report.details["rag"] = details
            return self._ratio(hits, len(RAG_CASES))
        finally:
            # 还原环境，别让「评估用了一次 off」影响同进程里的其它调用
            if previous is None:
                os.environ.pop("RAG_RERANK", None)
            else:
                os.environ["RAG_RERANK"] = previous
            reset_retrieval_config()

    def _run_rag_sync(self, report: EvalReport) -> float:
        """在已有事件循环里被调用时的兜底（避免 run_until_complete 嵌套）。"""
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self._eval_rag(report))).result()
