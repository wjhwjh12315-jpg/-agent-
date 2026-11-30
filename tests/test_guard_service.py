"""合规校验测试。"""

from datetime import timedelta

from config.time_config import time_config
from services.guard_service import ComplianceGuard


def _future(hours: int = 6):
    return time_config.now() + timedelta(hours=hours)


def test_minor_is_blocked():
    guard = ComplianceGuard()
    result = guard.check_order({"customer_age": 16})
    assert result.blocked
    assert not result.passed
    assert any(v.code == "minor_not_allowed" for v in result.violations)


def test_adult_passes():
    guard = ComplianceGuard()
    assert guard.check_order({"customer_age": 24}).passed


def test_account_share_requires_risk_ack():
    guard = ComplianceGuard()
    blocked = guard.check_order({"wants_account_share": True, "risk_ack": False})
    assert blocked.blocked
    assert blocked.violations[0].code == "account_share_no_ack"

    ok = guard.check_order({"wants_account_share": True, "risk_ack": True})
    assert ok.passed


def test_large_amount_requires_human_not_block():
    guard = ComplianceGuard()
    result = guard.check_order({"amount": 5000})
    assert result.passed          # 不阻断
    assert result.requires_human  # 但转人工
    assert result.violations[0].code == "amount_manual_review"


def test_absolute_promise_detected():
    guard = ComplianceGuard()
    for text in ["百分百出金", "包上分", "必出保底", "绝对无风险"]:
        assert not guard.check_message(text).passed, text


def test_sanitize_rewrites_promise():
    guard = ComplianceGuard()
    cleaned = guard.sanitize("我们百分百出金，包上分")
    assert "百分百" not in cleaned
    assert "包上分" not in cleaned


def test_reschedule_blocked_after_start():
    guard = ComplianceGuard()
    order = {"status": "ongoing", "start_time": _future(1)}
    assert not guard.check_reschedule(order).passed


def test_late_reschedule_requires_review():
    guard = ComplianceGuard()
    order = {"status": "dispatched", "start_time": time_config.now() + timedelta(minutes=30)}
    result = guard.check_reschedule(order)
    assert result.passed
    assert result.requires_human


def test_free_reschedule_window():
    guard = ComplianceGuard()
    order = {"status": "pending", "start_time": _future(10)}
    result = guard.check_reschedule(order)
    assert result.passed
    assert not result.requires_human


def test_refund_not_self_service_after_start():
    guard = ComplianceGuard()
    assert not guard.check_refund({"status": "ongoing"}).passed
    assert not guard.check_refund({"status": "completed"}).passed
    assert guard.check_refund({"status": "pending"}).passed
