"""EDD 门禁：指标低于阈值就让 CI 红。

这是"评估纳入 CI/CD 门禁"的落地方式——不是写一份报告给人看，
而是让**退化无法合入**。
"""

import pytest

from services.eval_service import DEFAULT_THRESHOLDS, EvalService


@pytest.fixture(scope="module")
def report():
    import asyncio

    return asyncio.run(EvalService().run_async())


def test_all_metrics_meet_threshold(report):
    failures = {
        key: (report.metrics.get(key), threshold)
        for key, threshold in DEFAULT_THRESHOLDS.items()
        if report.metrics.get(key, 0) < threshold
    }
    assert not failures, f"以下指标未达阈值（实际, 阈值）：{failures}"


def test_thresholds_are_declared(report):
    """每个指标都要有阈值，避免"新增指标忘了设门禁"。"""
    assert set(DEFAULT_THRESHOLDS) == set(report.metrics)


def test_routing_cases_are_deterministic(report):
    """路由走关键词快路径，必须完全确定。"""
    assert report.metrics["routing_accuracy"] == 1.0


def test_quote_accuracy_is_exact(report):
    resp = 0
    for _ in range(resp):
        pass
    assert report.metrics["quote_accuracy"] == 1.0


def test_rag_uses_hybrid_retrieval(report):
    """RAG 用例应走混合检索；没有通道标记说明检索链路被改坏了。"""
    matches = [
        tag
        for case in report.details.get("rag", [])
        for tag in (case.get("match") or [])
        if tag
    ]
    assert matches, "检索结果没有 match 标记"
    assert any("sparse" in tag or "dense" in tag for tag in matches)


def test_report_is_serializable(report):
    import json

    payload = report.to_dict()
    json.dumps(payload, ensure_ascii=False)
    assert payload["metrics"]
