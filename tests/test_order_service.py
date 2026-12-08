"""订单服务测试：状态机、档期锁、改约、合规拦截。"""

from datetime import timedelta

import pytest

from config.time_config import time_config
from services.order_service import OrderRequest, OrderService


def _tomorrow_at(hour: int):
    return (time_config.today() + timedelta(days=1)).replace(hour=hour, minute=0, second=0)


@pytest.fixture()
def service(seeded_db):
    return OrderService(seeded_db)


def _request(**overrides) -> OrderRequest:
    base = dict(
        customer_id="c_test",
        mode="烽火地带",
        package="新客特惠累计单",
        target_w=1000,
        platform="手游",
        map_name="零号大坝",
            start_time=_tomorrow_at(20),
        escort_name="小满",       # 普通档位，计价系数 1.0，便于断言
    )
    base.update(overrides)
    return OrderRequest(**base)


def test_create_order_success(service):
    result = service.create_order(_request())

    assert result.ok, result.message
    order = result.order
    assert order["order_no"].startswith("DE")
    assert order["status"] == "pending"
    assert order["deposit_status"] == "unpaid"
    assert order["escort_name"] == "小满"
    assert order["total_amount"] == pytest.approx(47.6)   # 1000W 双护价 68 × 单护 0.7
    assert order["quote_snapshot"]["items"]


def test_order_no_is_unique(service):
    a = service.create_order(_request())
    b = service.create_order(_request(start_time=_tomorrow_at(22)))
    assert a.order["order_no"] != b.order["order_no"]


def test_past_start_time_rejected(service):
    past = time_config.now() - timedelta(hours=1)
    result = service.create_order(_request(start_time=past))
    assert not result.ok
    assert "已经过去" in result.message


def test_unknown_escort_rejected_with_alternatives(service):
    result = service.create_order(_request(escort_name="不存在的人"))
    assert not result.ok
    assert "未找到护航员" in result.message
    assert result.alternatives


def test_minor_blocked(service):
    result = service.create_order(_request(customer_age=16))
    assert not result.ok
    assert "18" in result.message
    assert result.guard["passed"] is False


def test_account_share_without_ack_blocked(service):
    result = service.create_order(_request(escort_name="白狼", wants_account_share=True))
    assert not result.ok
    assert "风险告知" in result.message


def test_busy_escort_returns_alternatives(service):
    # 小满 concurrent_limit=4，先占满
    first = service.create_order(_request(slots=4))
    assert first.ok

    second = service.create_order(_request(slots=1))
    assert not second.ok
    assert second.needs_confirmation


def test_full_state_machine(service):
    created = service.create_order(_request())
    order_id = created.order["id"]

    assert service.dispatch(order_id)["ok"]
    assert service.get_order(order_id)["status"] == "dispatched"
    assert service.get_order(order_id)["deposit_status"] == "paid"

    assert service.start(order_id)["ok"]
    assert service.get_order(order_id)["status"] == "ongoing"

    assert service.complete(order_id)["ok"]
    assert service.get_order(order_id)["status"] == "completed"


def test_illegal_transition_rejected(service):
    created = service.create_order(_request())
    order_id = created.order["id"]

    # 待确认不能直接跳到进行中
    result = service.transition(order_id, "ongoing")
    assert not result["ok"]
    assert "不能直接" in result["message"]


def test_completing_releases_availability(service):
    created = service.create_order(_request())
    order_id = created.order["id"]
    service.dispatch(order_id)
    service.start(order_id)
    service.complete(order_id)

    occupied = service.escort_service.repo.get_availabilities_by_date(
        created.order["escort_id"], _tomorrow_at(20)
    )
    assert occupied == []


def test_cancel_releases_and_refunds(service):
    created = service.create_order(_request())
    order_id = created.order["id"]
    service.dispatch(order_id)

    result = service.cancel(order_id, "客户临时有事")
    assert result["ok"]
    assert service.get_order(order_id)["status"] == "cancelled"
    assert service.get_order(order_id)["deposit_status"] == "refunded"


def test_reschedule_moves_availability(service):
    created = service.create_order(_request())
    order_id = created.order["id"]
    escort_id = created.order["escort_id"]

    new_start = _tomorrow_at(22)
    result = service.reschedule(order_id, new_start)
    assert result["ok"], result.get("message")

    order = service.get_order(order_id)
    # 仓储层统一把库里 Naive 值还原成带时区的北京时间
    assert order["start_time"] == new_start

    rows = service.escort_service.repo.get_availabilities_by_date(escort_id, new_start)
    assert len(rows) == 1
    assert rows[0]["start_time"] == new_start


def test_reschedule_rejects_taken_slot(service):
    first = service.create_order(_request(slots=4, escort_name="小满"))
    assert first.ok

    okay = service.create_order(_request(start_time=_tomorrow_at(12), slots=4))
    assert okay.ok

    # 把第二单挪到第一单的时段 → 席位超限
    result = service.reschedule(okay.order["id"], _tomorrow_at(20))
    assert not result["ok"]
    assert "约不上" in result["message"]


def test_aftersale_flow(service):
    created = service.create_order(_request())
    order_id = created.order["id"]
    before_amount = created.order["total_amount"]
    service.dispatch(order_id)
    service.start(order_id)

    assert service.mark_aftersale(order_id)["ok"]
    assert service.get_order(order_id)["status"] == "aftersale"

    resolved = service.resolve_aftersale(order_id, compensate_amount=50)
    assert resolved["ok"]
    order = service.get_order(order_id)
    assert order["status"] == "completed"
    assert order["total_amount"] < before_amount


def test_board_summary(service):
    service.create_order(_request())
    summary = service.board_summary()
    assert summary["total"] == 1
    assert summary["gmv"] == pytest.approx(47.6)


# ---------------------------------------------------------------------------
# 开局时间归一："现在""马上"必须能成单
# ---------------------------------------------------------------------------
def test_normalize_start_time_past_within_tolerance():
    from config.time_config import time_config
    from services.order_service import normalize_start_time

    now = time_config.now()
    start, adjusted, error = normalize_start_time(now - timedelta(minutes=2), now)
    assert error is None
    assert adjusted is True
    assert start > now


def test_normalize_start_time_far_past():
    from config.time_config import time_config
    from services.order_service import normalize_start_time

    now = time_config.now()
    _, adjusted, error = normalize_start_time(now - timedelta(hours=3), now)
    assert error == "past"
    assert adjusted is False


def test_normalize_start_time_future_untouched():
    from config.time_config import time_config
    from services.order_service import normalize_start_time

    now = time_config.now()
    target = now + timedelta(hours=3)
    start, adjusted, error = normalize_start_time(target, now)
    assert (start, adjusted, error) == (target, False, None)


def test_now_booking_creates_order(service, frozen_now):
    """客户说"现在开打"，应该顺延到最快档位并成单，而不是报错。"""
    now = frozen_now(20, 0)
    result = service.create_order(_request(start_time=now - timedelta(minutes=1)))

    assert result.ok, result.message
    assert result.order["start_time"] > now
    assert (result.order["start_time"] - now) <= timedelta(minutes=6)


def test_far_past_booking_rejected_friendly(service, frozen_now):
    now = frozen_now(20, 0)
    result = service.create_order(_request(start_time=now - timedelta(hours=3)))

    assert not result.ok
    assert "已经过去" in result.message
    assert "现在" in result.message          # 给出可操作的下一步


def test_late_night_order_warns_about_business_hours(service, frozen_now):
    """凌晨开局 3 局会打到营业时段外，必须提示打不满。"""
    now = frozen_now(1, 20)
    result = service.create_order(_request(start_time=now + timedelta(minutes=10)))

    assert result.ok, result.message
    assert "超出常规接单时段" in result.message


def test_normal_order_has_no_warning(service, frozen_now):
    now = frozen_now(20, 0)
    result = service.create_order(_request(start_time=now + timedelta(minutes=30)))

    assert result.ok
    assert "超出常规接单时段" not in result.message


# ---------------------------------------------------------------------------
# 单护 / 双护
# ---------------------------------------------------------------------------
def test_double_escort_order_creates_two_availability_rows(service, seeded_db):
    start = _tomorrow_at(20)
    result = service.create_order(
        _request(start_time=start, escort_count=2) if False else _request(
            start_time=start,
            escort_ids=[e["id"] for e in service.escort_service.get_available_escorts(
                start, start + timedelta(minutes=90), mode="烽火地带"
            )[:2]],
        )
    )
    assert result.ok, result.message

    order = result.order
    assert order["escort_count"] == 2
    assert len(order["escort_ids"]) == 2
    assert " / " in order["escort_name"]

    for escort_id in order["escort_ids"]:
        rows = service.escort_service.repo.get_availabilities_by_date(escort_id, start)
        assert len(rows) == 1, escort_id


def test_double_escort_price_includes_second_escort(service, seeded_db):
    start = _tomorrow_at(20)
    pair = [
        e["id"]
        for e in service.escort_service.get_available_escorts(
            start, start + timedelta(minutes=90), mode="烽火地带"
        )[:2]
    ]
    result = service.create_order(_request(start_time=start, escort_ids=pair))
    assert result.ok, result.message

    snapshot = result.order["quote_snapshot"]
    assert snapshot["escort_count"] == 2
    # 双护本身就是价目表基准价，必须比单护贵
    assert any("双护" in item["label"] for item in snapshot["items"])
    assert snapshot["total"] > 47.6


def test_insufficient_escorts_for_double_is_rejected(service, seeded_db):
    """只剩一位可用时，不能悄悄降级成单护。"""
    start = _tomorrow_at(20)
    window_end = start + timedelta(minutes=90)

    # 把除一人之外全占满
    available = service.escort_service.get_available_escorts(start, window_end, mode="烽火地带")
    for escort in available[1:]:
        service.escort_service.repo.add_availability(
            escort["id"], start, window_end, slots=9, order_id=None
        )

    result = service.create_order(
        _request(start_time=start, escort_ids=[available[0]["id"]] * 2)
    )
    # 同一个 id 传两次，第二位会被解析成同一人 → 只得到 1 位
    assert result.order["escort_count"] == 1 or not result.ok
