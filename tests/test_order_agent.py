"""约局 Agent 端到端测试（假模型，离线）。

流程契约（这是本文件的重点）：
1. 信息不全时**逐项追问**，一次一个：模式 → 时间 → 局数 → 套餐 → 护航员偏好
2. 全部齐了**先出摘要**，此订单还不存在
3. 客户回「可以」才真正建单
"""

import json
from datetime import timedelta

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agents.order_agent import OrderAgent
from config.time_config import time_config
from services.order_service import OrderService


def _tomorrow_at(hour: int):
    return (time_config.today() + timedelta(days=1)).replace(hour=hour, minute=0, second=0)


def _payload(**overrides) -> str:
    data = {
        "intent": "order",
        "mode": "烽火地带",
        "package": "新客特惠累计单",
        "platform": "手游",
        "target_w": 1000,
        "map_name": "未知",
        "rounds": 3,
        "start_time": time_config.format_datetime(_tomorrow_at(20)),
        "escort_name": "小满",
        "gender": "未知",
        "escort_count": 1,
        "slots": 1,
        "needs_guarantee": False,
        "wants_account_share": False,
        "risk_ack": False,
        "customer_age": "未知",
        "confirmation": "未知",
        "accept_recommendation": False,
        "remark": "",
        "unrelated": False,
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


def _confirm_payload() -> str:
    return _payload(
        intent="confirm",
        confirmation="yes",
        mode="未知", package="未知", rounds="未知", escort_count="未知", start_time="未知",
        map_name="未知", escort_name="未知",
    )


async def _run(agent: OrderAgent, text: str, category=None) -> str:
    chunks = []
    async for token in agent.run_stream(text, category=category):
        chunks.append(token)
    return "".join(chunks)


def _set_parser(agent: OrderAgent, payload: str) -> None:
    agent.input_parser.llm = FakeListChatModel(responses=[payload])


async def _place(agent: OrderAgent, text: str, confirm: str = "可以") -> str:
    """跑一轮出摘要，再回一句确认，返回两轮合并文本。"""
    first = await _run(agent, text)
    if "回「可以」" not in first:
        return first
    _set_parser(agent, _confirm_payload() if confirm == "可以" else _payload(
        intent="confirm", confirmation="no",
        mode="未知", package="未知", rounds="未知", escort_count="未知", start_time="未知",
        map_name="未知", escort_name="未知",
    ))
    second = await _run(agent, confirm)
    return first + "\n=== 确认后 ===\n" + second


@pytest.fixture()
def make_agent(seeded_db):
    def _make(response: str, monkeypatch):
        monkeypatch.setattr(
            "agents.order_agent.create_chat_model",
            lambda temperature=0, max_tokens=None, **_: FakeListChatModel(responses=[response]),
        )
        return OrderAgent(db=seeded_db)

    return _make


# ---------------------------------------------------------------------------
# 一、逐项追问
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_asks_mode_first(make_agent, monkeypatch, seeded_db):
    agent = make_agent(
        _payload(mode="未知", start_time="未知", rounds="未知", package="未知", escort_name="未知"),
        monkeypatch,
    )
    reply = await _run(agent, "我想约个护航")

    assert "烽火地带还是全面战场" in reply
    assert OrderService(seeded_db).list_orders() == []


@pytest.mark.asyncio
async def test_asks_time_after_mode(make_agent, monkeypatch):
    agent = make_agent(
        _payload(start_time="未知", rounds="未知", package="未知", escort_name="未知"),
        monkeypatch,
    )
    reply = await _run(agent, "烽火地带")
    assert "几点开打" in reply


@pytest.mark.asyncio
async def test_asks_target_w(make_agent, monkeypatch):
    """套餐定了、但没说保底收益时，要问 W 而不是局数。"""
    agent = make_agent(_payload(target_w="未知", escort_name="小满"), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，新客特惠累计单")
    assert "保底想要多少" in reply


@pytest.mark.asyncio
async def test_asks_platform(make_agent, monkeypatch):
    agent = make_agent(_payload(platform="未知", escort_name="小满"), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，新客特惠累计单，1000W")
    assert "手游还是 PC" in reply


@pytest.mark.asyncio
async def test_asks_package(make_agent, monkeypatch):
    agent = make_agent(_payload(package="未知", escort_name="未知"), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，三局")
    assert "套餐" in reply


@pytest.mark.asyncio
async def test_asks_escort_preference(make_agent, monkeypatch):
    """客户没点名护航员时，必须先问一句，而不是直接替他挑。"""
    agent = make_agent(_payload(escort_name="未知"), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，三局，新手带飞")
    assert "有想点的护航员" in reply


@pytest.mark.asyncio
async def test_no_preference_then_system_picks(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_payload(escort_name="未知"), monkeypatch)
    await _run(agent, "明天晚上八点，烽火地带，三局，新手带飞")

    _set_parser(agent, _payload(escort_name="未知", accept_recommendation=True))
    reply = await _run(agent, "没有，你推荐")

    assert "主护：" in reply            # 摘要里给出了具体人选
    assert OrderService(seeded_db).list_orders() == []


# ---------------------------------------------------------------------------
# 二、先摘要后建单
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_preview_does_not_create_order(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_payload(), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，三局，找小满")

    assert "先跟你核对一遍" in reply
    assert "回「可以」" in reply
    assert "合计" in reply
    assert OrderService(seeded_db).list_orders() == []      # 关键：还没建单


@pytest.mark.asyncio
async def test_confirm_creates_order(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_payload(), monkeypatch)
    await _run(agent, "明天晚上八点，烽火地带，三局，找小满")

    _set_parser(agent, _confirm_payload())
    reply = await _run(agent, "可以")

    assert "订单已创建" in reply
    orders = OrderService(seeded_db).list_orders()
    assert len(orders) == 1
    assert orders[0]["escort_name"] == "小满"


@pytest.mark.asyncio
async def test_decline_lets_customer_change(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_payload(), monkeypatch)
    await _run(agent, "明天晚上八点，烽火地带，三局，找小满")

    _set_parser(agent, _payload(intent="confirm", confirmation="no"))
    reply = await _run(agent, "不要")

    assert "要改哪一项" in reply
    assert OrderService(seeded_db).list_orders() == []
    assert agent.draft["mode"] == "烽火地带"                  # 草稿还在


@pytest.mark.asyncio
async def test_new_condition_rebuilds_preview(make_agent, monkeypatch, seeded_db):
    """确认阶段客户改条件（比如局数），要重新出摘要而不是直接建单。"""
    agent = make_agent(_payload(), monkeypatch)
    await _run(agent, "明天晚上八点，烽火地带，三局，找小满")

    _set_parser(agent, _payload(target_w=2000, escort_name="小满"))
    reply = await _run(agent, "改成保底两千万")

    assert "先跟你核对一遍" in reply
    assert "2000W" in reply
    assert OrderService(seeded_db).list_orders() == []


@pytest.mark.asyncio
async def test_minor_blocked_at_confirm(make_agent, monkeypatch, seeded_db):
    """合规校验发生在建单那一刻（摘要阶段不拦，因为还没成单）。"""
    agent = make_agent(_payload(customer_age=15), monkeypatch)
    preview = await _run(agent, "明天晚上八点，烽火地带，三局，找小满")
    assert "先跟你核对一遍" in preview

    _set_parser(agent, _confirm_payload())
    reply = await _run(agent, "可以")

    assert "18" in reply
    assert OrderService(seeded_db).list_orders() == []


@pytest.mark.asyncio
async def test_defaults_are_disclosed_in_preview(make_agent, monkeypatch):
    """客户一直不答局数/套餐时用默认值，但必须在摘要里标出来。"""
    agent = make_agent(_payload(rounds="未知", package="未知", escort_name="小满"), monkeypatch)

    reply = await _run(agent, "明天晚上八点，烽火地带")
    # 第一次问局数；再问一次套餐；第三次仍不答 → 回落默认并在摘要标注
    reply += await _run(agent, "明天晚上八点，烽火地带")
    reply += await _run(agent, "明天晚上八点，烽火地带")

    assert "你没说" in reply


# ---------------------------------------------------------------------------
# 三、异常与边界
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_parse_failure_asks_again(make_agent, monkeypatch, seeded_db):
    agent = make_agent("抱歉，我不太确定。", monkeypatch)
    reply = await _run(agent, "嗯……")

    assert "没太听明白" in reply
    assert OrderService(seeded_db).list_orders() == []


@pytest.mark.asyncio
async def test_past_time_rejected_friendly(make_agent, monkeypatch, seeded_db, frozen_now):
    now = frozen_now(20, 0)
    agent = make_agent(
        _payload(start_time=time_config.format_datetime(now - timedelta(hours=3))),
        monkeypatch,
    )
    reply = await _run(agent, "约今天中午")

    assert "已经过去" in reply
    assert OrderService(seeded_db).list_orders() == []


@pytest.mark.asyncio
async def test_no_escort_available_hint(make_agent, monkeypatch):
    agent = make_agent(
        _payload(
            escort_name="未知",
            accept_recommendation=True,
            start_time=time_config.format_datetime(_tomorrow_at(6)),
        ),
        monkeypatch,
    )
    reply = await _run(agent, "约明天早上六点，随便找个")

    assert "暂时没有能接单" in reply or "最早能约" in reply


@pytest.mark.asyncio
async def test_escort_swap_is_disclosed(make_agent, monkeypatch, seeded_db):
    """点名的护航员约不上时，摘要里要说明换成了谁。"""
    from services.order_service import OrderRequest

    service = OrderService(seeded_db)
    start = _tomorrow_at(20)
    occupied = service.create_order(
        OrderRequest(
            customer_id="other", mode="烽火地带", package="新手带飞",
            rounds=3, start_time=start, escort_name="疾风", slots=3,
        )
    )
    assert occupied.ok, occupied.message

    agent = make_agent(_payload(escort_name="疾风", start_time=time_config.format_datetime(start)), monkeypatch)
    reply = await _run(agent, "明天八点，烽火地带，三局，找疾风")

    assert "给你换成" in reply
    assert OrderService(seeded_db).list_orders(customer_id="default_customer") == []


@pytest.mark.asyncio
async def test_duplicate_order_is_not_created_twice(make_agent, monkeypatch, seeded_db):
    """同样的参数再走一遍：会出摘要，但确认时被判定为重复，不会建第二单。"""
    agent = make_agent(_payload(), monkeypatch)
    await _place(agent, "明天晚上八点，烽火地带，三局，找小满")
    assert len(OrderService(seeded_db).list_orders()) == 1

    _set_parser(agent, _payload())
    preview = await _run(agent, "再来一单一样的")
    assert "先跟你核对一遍" in preview

    _set_parser(agent, _confirm_payload())
    second = await _run(agent, "可以")

    assert "已经建好了" in second
    assert len(OrderService(seeded_db).list_orders()) == 1


@pytest.mark.asyncio
async def test_different_time_creates_second_order(make_agent, monkeypatch, seeded_db):
    now = time_config.now()
    agent = make_agent(
        _payload(start_time=time_config.format_datetime(_tomorrow_at(20))), monkeypatch
    )
    await _place(agent, "约一单")

    _set_parser(agent, _payload(start_time=time_config.format_datetime(_tomorrow_at(22))))
    await _run(agent, "再约九点那场")
    _set_parser(agent, _confirm_payload())
    await _run(agent, "可以")

    assert len(OrderService(seeded_db).list_orders()) == 2


# ---------------------------------------------------------------------------
# 四、售后
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_aftersale_without_order(make_agent, monkeypatch):
    agent = make_agent(_payload(intent="aftersale"), monkeypatch)
    reply = await _run(agent, "我想退款", category="aftersale")

    assert "没查到你名下的订单" in reply


@pytest.mark.asyncio
async def test_aftersale_shows_recent_order(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_payload(), monkeypatch)
    await _place(agent, "约明天八点")

    _set_parser(agent, _payload(intent="aftersale", start_time="未知"))
    reply = await _run(agent, "我这单什么情况", category="aftersale")

    assert "查到了" in reply
    assert "单号" in reply


@pytest.mark.asyncio
async def test_aftersale_with_new_time_actually_reschedules(
    make_agent, monkeypatch, seeded_db, frozen_now
):
    now = frozen_now(20, 0)
    agent = make_agent(
        _payload(start_time=time_config.format_datetime(now + timedelta(hours=1))), monkeypatch
    )
    await _place(agent, "约一单")

    service = OrderService(seeded_db)
    order = service.list_orders()[0]
    new_start = now + timedelta(hours=3)

    _set_parser(agent, _payload(intent="aftersale", start_time=time_config.format_datetime(new_start)))
    reply = await _run(agent, "改到后面一点", category="aftersale")

    assert "改约" in reply or "已改" in reply
    assert service.get_order(order["id"])["start_time"] == new_start


@pytest.mark.asyncio
async def test_aftersale_mentioning_time_without_action_does_not_reschedule(
    make_agent, monkeypatch, seeded_db
):
    agent = make_agent(_payload(), monkeypatch)
    await _place(agent, "约明天八点")
    original = OrderService(seeded_db).list_orders()[0]

    _set_parser(agent, _payload(intent="aftersale"))
    reply = await _run(agent, "明天我可能有点忙", category="aftersale")

    assert "已改约到" not in reply
    after = OrderService(seeded_db).get_order(original["id"])
    assert after["start_time"] == original["start_time"]


# ---------------------------------------------------------------------------
# 五、寒暄
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_bare_ack_after_order_does_not_restart_flow(
    make_agent, monkeypatch, seeded_db, frozen_now
):
    now = frozen_now(20, 0)
    agent = make_agent(
        _payload(start_time=time_config.format_datetime(now + timedelta(hours=1))), monkeypatch
    )
    await _place(agent, "约一单")
    order_no = OrderService(seeded_db).list_orders()[0]["order_no"]

    _set_parser(agent, _confirm_payload())
    reply = await _run(agent, "可以")

    assert "还差" not in reply
    assert order_no in reply


@pytest.mark.asyncio
async def test_bare_ack_without_order_gives_short_hint(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_confirm_payload(), monkeypatch)
    reply = await _run(agent, "好的")

    assert "还差" not in reply
    assert "约局" in reply


# ---------------------------------------------------------------------------
# 单护 / 双护 · 性别
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_asks_single_or_double(make_agent, monkeypatch):
    agent = make_agent(_payload(escort_count="未知"), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，三局，新手带飞，找小满")
    assert "单护还是双护" in reply


@pytest.mark.asyncio
async def test_double_escort_preview_shows_both(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_payload(escort_count=2, escort_name="未知", accept_recommendation=True), monkeypatch)
    reply = await _run(agent, "双护，明天晚上八点，烽火地带，三局，新手带飞")

    assert "双护" in reply
    assert "主护：" in reply
    assert "副手：" in reply
    assert OrderService(seeded_db).list_orders() == []


@pytest.mark.asyncio
async def test_double_escort_order_after_confirm(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_payload(escort_count=2, escort_name="未知", accept_recommendation=True), monkeypatch)
    await _run(agent, "双护，明天晚上八点，烽火地带，三局，新手带飞")

    _set_parser(agent, _confirm_payload())
    reply = await _run(agent, "可以")

    assert "订单已创建" in reply
    orders = OrderService(seeded_db).list_orders()
    assert len(orders) == 1
    assert orders[0]["escort_count"] == 2
    assert len(orders[0]["escort_ids"]) == 2


@pytest.mark.asyncio
async def test_gender_preference_filters_escort(make_agent, monkeypatch, seeded_db):
    """客户要女护航员时，推荐的主护必须是女的。"""
    agent = make_agent(
        _payload(gender="女", escort_name="未知", accept_recommendation=True), monkeypatch
    )
    reply = await _run(agent, "明天晚上八点，烽火地带，三局，新手带飞，要个女护航员")

    assert "主护：" in reply
    female_names = {e["name"] for e in OrderService(seeded_db).escort_service.get_all() if e["gender"] == "女"}
    assert any(name in reply for name in female_names)


@pytest.mark.asyncio
async def test_named_escort_gender_conflict_is_explained(make_agent, monkeypatch):
    """点名的人和要求的性别不符时，要说清楚并给替补。"""
    agent = make_agent(_payload(escort_name="疾风", gender="女"), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，三局，找疾风，要女的")

    assert "不符" in reply or "给你换成" in reply


# ---------------------------------------------------------------------------
# 多档套餐：问清具体要哪种
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_asks_which_option_for_multi_tier_package(make_agent, monkeypatch):
    agent = make_agent(_payload(package="特色赌红单", target_w="未知", escort_name="小满"), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，特色赌红单，双护，手游")

    assert "有 3 种" in reply
    assert "火箭燃料" in reply
    assert "浮力设备" in reply


@pytest.mark.asyncio
async def test_option_choice_sets_tier_and_price(make_agent, monkeypatch, seeded_db):
    agent = make_agent(_payload(package="特色赌红单", target_w="未知", escort_name="小满"), monkeypatch)
    await _run(agent, "明天晚上八点，烽火地带，特色赌红单，双护，手游")

    # 第二轮直接说物资名
    _set_parser(agent, _payload(package="特色赌红单", target_w="未知", escort_name="小满"))
    reply = await _run(agent, "要浮力设备")

    assert "1999W" in reply
    assert "379" in reply          # 手游双护价
    assert OrderService(seeded_db).list_orders() == []


@pytest.mark.asyncio
async def test_option_choice_by_ordinal(make_agent, monkeypatch):
    agent = make_agent(_payload(package="特色赌红单", target_w="未知", escort_name="小满"), monkeypatch)
    await _run(agent, "明天晚上八点，烽火地带，特色赌红单，双护，手游")

    _set_parser(agent, _payload(package="特色赌红单", target_w="未知", escort_name="小满"))
    reply = await _run(agent, "第二个")

    assert "1500W" in reply
    assert "488" in reply


@pytest.mark.asyncio
async def test_single_tier_package_does_not_ask_option(make_agent, monkeypatch):
    """新客特惠累计单是按 W 分档，不问"要哪种"。"""
    agent = make_agent(_payload(escort_name="小满"), monkeypatch)
    reply = await _run(agent, "明天晚上八点，烽火地带，新客特惠累计单，单护，手游，1000W")

    assert "有 7 种" not in reply
    assert "先跟你核对一遍" in reply


@pytest.mark.asyncio
async def test_option_defaults_to_first_when_unanswered(make_agent, monkeypatch):
    agent = make_agent(_payload(package="特色赌红单", target_w="未知", escort_name="小满"), monkeypatch)
    await _run(agent, "明天晚上八点，烽火地带，特色赌红单，双护，手游")

    # 第二轮答非所问 → 取默认档（火箭燃料 1388W）并标注
    _set_parser(agent, _payload(package="特色赌红单", target_w="未知", escort_name="小满"))
    reply = await _run(agent, "嗯……随便吧")

    assert "1388W" in reply
    assert "338" in reply
