"""报价服务测试：按保底收益（W）查价目表计价。

计价模型：
    价目表档位价（手游/PC · 双护）× 单护折算 × 车队优惠；固定档套餐不需要报 W
"""

import json

import pytest

from services.price_table import SINGLE_ESCORT_RATE
from services.quote_service import QuoteService


@pytest.fixture()
def service():
    return QuoteService()


# ---------------------------------------------------------------------------
# 保底收益计价
# ---------------------------------------------------------------------------
def test_tier_lookup_by_target_w(service):
    """1000W 落在「1000W–1888W」档 → 手游双护 68 元。"""
    q = service.quote(package="新客特惠累计单", target_w=1000, platform="手游", escort_count=2)
    assert q.tier_label.startswith("新客特惠 累计收益 1000W")
    assert q.total == 68
    assert q.escort_count == 2


def test_single_escort_is_seventy_percent(service):
    single = service.quote(package="新客特惠累计单", target_w=1000, escort_count=1)
    double = service.quote(package="新客特惠累计单", target_w=1000, escort_count=2)

    assert single.total == pytest.approx(68 * SINGLE_ESCORT_RATE)
    # 关键业务要求：双护必须比单护贵
    assert double.total > single.total


def test_pc_is_more_expensive_than_mobile(service):
    mobile = service.quote(package="新客特惠累计单", target_w=1000, platform="手游", escort_count=2)
    pc = service.quote(package="新客特惠累计单", target_w=1000, platform="PC", escort_count=2)
    assert pc.total > mobile.total
    assert pc.total == 89
    assert mobile.total == 68


def test_higher_target_means_higher_price(service):
    low = service.quote(package="新客特惠累计单", target_w=900)
    high = service.quote(package="新客特惠累计单", target_w=2500)
    assert high.total > low.total


def test_fixed_package_needs_no_target_w(service):
    """固定档套餐（不出一直打 / 打到没枪声）不需要客户报保底。"""
    q = service.quote(package="单局赌约单", escort_count=2)
    assert q.total == 199
    assert q.target_w == 1000          # 取默认档的 W
    assert any("固定档" in note for note in q.notes)

    clear = service.quote(package="清图单", escort_count=2)
    assert clear.total == 100
    assert any("固定档" in note for note in clear.notes)


# ---------------------------------------------------------------------------
# 各套餐档位
# ---------------------------------------------------------------------------
def test_single_bet_package(service):
    q = service.quote(package="单局赌约单", target_w=1000, escort_count=2)
    assert q.total == 199
    assert "不出一直打" in q.tier_label


def test_streak_package_uses_brick_tier(service):
    q = service.quote(package="连撤赌约单", target_w=1288, escort_count=2)
    assert q.total == 268


def test_red_gamble_package(service):
    q = service.quote(package="特色赌红单", target_w=1388, escort_count=2)
    assert q.total == 338


def test_unknown_package_falls_back_with_note(service):
    q = service.quote(package="不存在的套餐", target_w=1000)
    assert q.notes
    assert any("人工确认" in note for note in q.notes)
    assert q.total > 0


def test_out_of_table_target_is_flagged(service):
    q = service.quote(package="新客特惠累计单", target_w=9500)
    assert q.notes
    assert any("不在价目表档位内" in note for note in q.notes)


# ---------------------------------------------------------------------------
# 全面战场仍按局
# ---------------------------------------------------------------------------
def test_rank_mode_prices_by_rounds(service):
    q = service.quote(package="排位冲段", rounds=3, escort_count=1, mode="全面战场")
    assert q.total == pytest.approx(22 * 3)
    assert q.factors["pricing"] == "by_rounds"

    double = service.quote(package="排位冲段", rounds=3, escort_count=2, mode="全面战场")
    assert double.total > q.total


# ---------------------------------------------------------------------------
# 快照
# ---------------------------------------------------------------------------
def test_snapshot_is_json_serializable_and_replayable(service):
    q = service.quote(
        package="新客特惠累计单", target_w=2500, platform="PC",
        escort_count=2,
    )
    snapshot = q.to_snapshot()
    assert json.loads(json.dumps(snapshot, ensure_ascii=False))["total"] == snapshot["total"]
    assert snapshot["target_w"] == 2500
    assert snapshot["platform"] == "PC"
    assert snapshot["escort_count"] == 2

    assert service.replay(snapshot).total == pytest.approx(q.total)


def test_explain_contains_tier_and_total(service):
    q = service.quote(package="新客特惠累计单", target_w=1000, escort_count=1)
    text = q.explain()
    assert "价目表档位" in text
    assert "单护折算" in text
    assert "合计" in text
    assert "保底 1000W" in text


def test_escort_count_normalized(service):
    q = service.quote(package="新客特惠累计单", target_w=1000, escort_count=5)
    assert q.escort_count == 2


# ---------------------------------------------------------------------------
# 多档套餐的选项匹配
# ---------------------------------------------------------------------------
def test_option_matching_by_keyword():
    from services.price_table import match_option

    assert match_option("特色赌红单", "要浮力设备") == 2
    assert match_option("特色赌红单", "包出火箭燃料") == 0
    assert match_option("特色赌红单", "满红和金") == 1
    assert match_option("连撤赌约单", "两块砖") == 1
    assert match_option("清图单", "监狱清图") == 1


def test_option_matching_by_ordinal():
    from services.price_table import match_option

    assert match_option("特色赌红单", "第二个") == 1
    assert match_option("特色赌红单", "2") == 1
    assert match_option("特色赌红单", "第3种") == 2


def test_option_matching_returns_none_when_unclear():
    from services.price_table import match_option

    assert match_option("特色赌红单", "随便") is None
    assert match_option("新客特惠累计单", "浮力设备") is None


def test_option_packages_need_choice():
    from services.price_table import needs_option_choice

    assert needs_option_choice("特色赌红单") is True
    assert needs_option_choice("连撤赌约单") is True
    assert needs_option_choice("新客特惠累计单") is False
    assert needs_option_choice("排位冲段") is False
