"""档期可用性测试：时段 × 席位双维约束。

护航业务允许一车多座，所以时段重叠不算冲突，只有席位超限才不可用。
"""

from datetime import timedelta

import pytest

from config.time_config import time_config
from services.escort_service import EscortService


def _tomorrow_at(hour: int):
    """明天的某个整点（保证在下单时段内、且一定在未来）。"""
    return (time_config.today() + timedelta(days=1)).replace(hour=hour, minute=0, second=0)


@pytest.fixture()
def service(seeded_db):
    return EscortService(seeded_db)


def test_seed_created(service):
    assert service.count() == 8


def test_available_when_slots_fit(service):
    escort = service.get_by_name("疾风")          # concurrent_limit = 3
    start = _tomorrow_at(20)
    end = start + timedelta(minutes=90)

    ok, reason = service.check_availability(escort["id"], start, end, slots=2)
    assert ok, reason


def test_reject_when_slots_exceed_limit(service):
    escort = service.get_by_name("疾风")          # 上限 3
    start = _tomorrow_at(20)
    end = start + timedelta(minutes=90)

    ok, reason = service.check_availability(escort["id"], start, end, slots=4)
    assert not ok
    assert "上限" in reason


def test_overlapping_orders_share_the_car(seeded_db):
    """同一时段可以拼车，只要席位不超限。"""
    from services.order_service import OrderRequest, OrderService

    order_service = OrderService(seeded_db)
    service = EscortService(seeded_db)
    escort = service.get_by_name("疾风")          # 上限 3

    start = _tomorrow_at(20)
    first = order_service.create_order(
        OrderRequest(
            customer_id="c1",
            mode="烽火地带",
            package="新手带飞",
            rounds=3,
            start_time=start,
            escort_name="疾风",
            slots=2,
        )
    )
    assert first.ok, first.message

    end = first.order["end_time"]
    # 还剩 1 席
    assert service.check_availability(escort["id"], start, end, slots=1)[0]
    assert not service.check_availability(escort["id"], start, end, slots=2)[0]


def test_release_frees_slots(seeded_db):
    from services.order_service import OrderRequest, OrderService

    order_service = OrderService(seeded_db)
    service = EscortService(seeded_db)
    escort = service.get_by_name("疾风")

    start = _tomorrow_at(20)
    created = order_service.create_order(
        OrderRequest(
            customer_id="c1",
            mode="烽火地带",
            package="新手带飞",
            rounds=3,
            start_time=start,
            escort_name="疾风",
            slots=3,          # 一次占满
        )
    )
    assert created.ok, created.message

    end = created.order["end_time"]
    assert not service.check_availability(escort["id"], start, end, slots=1)[0]

    service.release(created.order["id"])
    assert service.check_availability(escort["id"], start, end, slots=3)[0]


def test_offline_escort_rejected(service):
    escort = service.get_by_name("阿泽")   # status = offline
    start = _tomorrow_at(20)
    end = start + timedelta(minutes=90)

    ok, reason = service.check_availability(escort["id"], start, end)
    assert not ok
    assert "不在线" in reason


def test_outside_business_hours_rejected(service):
    escort = service.get_by_name("疾风")
    start = _tomorrow_at(6)      # 营业时间 12:00–次日 02:00
    end = start + timedelta(minutes=60)

    ok, reason = service.check_availability(escort["id"], start, end)
    assert not ok


def test_end_before_start_rejected(service):
    escort = service.get_by_name("疾风")
    start = _tomorrow_at(20)
    ok, _ = service.check_availability(escort["id"], start, start - timedelta(minutes=30))
    assert not ok


def test_available_list_filters_by_mode(service):
    start = _tomorrow_at(20)
    end = start + timedelta(minutes=90)

    hazard = service.get_available_escorts(start, end, mode="烽火地带")
    assert hazard
    assert all("烽火地带" in e["modes"] for e in hazard)

    warfare = service.get_available_escorts(start, end, mode="全面战场")
    assert all("全面战场" in e["modes"] for e in warfare)


def test_available_list_sorted_by_rating(service):
    start = _tomorrow_at(20)
    end = start + timedelta(minutes=90)
    escorts = service.get_available_escorts(start, end)
    ratings = [e["rating"] for e in escorts]
    assert ratings == sorted(ratings, reverse=True)


def test_duration_scales_with_target_w(service):
    """档期时长按保底收益估算：保底越高占用越久，并有上下限。"""
    low = service.duration_minutes(600, "新客特惠累计单")
    high = service.duration_minutes(2000, "新客特惠累计单")

    assert low >= 60 and high <= 240
    assert high > low
    assert service.duration_minutes(99999, "新客特惠累计单") == 240
    # 单局赌约固定一局时长
    assert service.duration_minutes(1000, "单局赌约单") == 90


def test_estimate_end_time_adds_duration(service):
    start = _tomorrow_at(20)
    end = service.estimate_end_time(start, 90)
    assert (end - start).total_seconds() == 90 * 60


# ---------------------------------------------------------------------------
# 性别
# ---------------------------------------------------------------------------
def test_seed_has_both_genders(service):
    genders = {e["gender"] for e in service.get_all()}
    assert genders == {"男", "女"}


def test_find_by_skill_filters_gender(service):
    female = service.find_by_skill(mode="烽火地带", gender="女")
    assert female
    assert all(e["gender"] == "女" for e in female)

    male = service.find_by_skill(mode="烽火地带", gender="男")
    assert male
    assert all(e["gender"] == "男" for e in male)


def test_available_list_respects_gender(service):
    start = _tomorrow_at(20)
    end = start + timedelta(minutes=90)
    female = service.get_available_escorts(start, end, mode="烽火地带", gender="女")
    assert female
    assert all(e["gender"] == "女" for e in female)
