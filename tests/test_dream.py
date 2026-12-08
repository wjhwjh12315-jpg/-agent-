"""AutoDream 测试：触发条件、增量回放、幂等、去重、冲突、任务锁。

覆盖简历第 4 条的四个要素。
"""

from datetime import datetime, timedelta

from config.time_config import time_config

import pytest

from services.dream_service import MIN_SESSIONS, STATUS_SKIPPED, STATUS_SUCCEEDED, DreamService

CUSTOMER = "c_dream"


@pytest.fixture()
def db(seeded_db):
    """本模块用带种子护航员的库：行为记录带 escort_id，需要外键存在。"""
    return seeded_db


def seed_behaviors(db, sessions: int, per_session: int = 1):
    """造 N 次会话的行为：每次会话下一单。"""
    for index in range(sessions):
        for _ in range(per_session):
            db.customers.record_behavior(
                customer_id=CUSTOMER,
                action_type="order",
                action_data={
                    "mode": "烽火地带",
                    "map_name": "长弓溪谷",
                    "escort_name": "疾风",
                    "package": "新客特惠累计单",
                },
                escort_id=1,
                session_id=f"s{index}",
            )


@pytest.fixture()
def service(db):
    return DreamService(db=db)


# ---------------------------------------------------------------------------
# 触发条件
# ---------------------------------------------------------------------------
def test_not_enough_sessions(service, db):
    seed_behaviors(db, MIN_SESSIONS - 1)
    can_run, reason = service.should_run(CUSTOMER)
    assert can_run is False
    assert "会话数不足" in reason


def test_ready_when_enough_sessions(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    can_run, _ = service.should_run(CUSTOMER)
    assert can_run is True


def test_blocked_within_interval(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    service.run(CUSTOMER, force=True)

    can_run, reason = service.should_run(CUSTOMER)
    assert can_run is False
    assert "不足" in reason


def test_ready_after_interval(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    service.run(CUSTOMER, force=True)

    later = time_config.now_naive() + timedelta(hours=25)
    can_run, _ = service.should_run(CUSTOMER, now=later)
    assert can_run is True


# ---------------------------------------------------------------------------
# 回放与幂等
# ---------------------------------------------------------------------------
def test_run_extracts_preferences(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    result = service.run(CUSTOMER)

    assert result["status"] == STATUS_SUCCEEDED
    assert result["applied"] > 0

    prefs = db.customers.get_preferences(CUSTOMER)
    values = {(row["preference_type"], row["preference_value"]) for row in prefs}
    assert ("mode", "烽火地带") in values
    assert ("escort", "疾风") in values


def test_second_run_is_idempotent(service, db):
    """checkpoint 保证只处理新行为：第二次跑 processed=0。"""
    seed_behaviors(db, MIN_SESSIONS)
    first = service.run(CUSTOMER, force=True)
    second = service.run(CUSTOMER, force=True)

    assert first["processed"] > 0
    assert second["processed"] == 0
    assert second["applied"] == 0


def test_new_behaviors_are_picked_up(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    service.run(CUSTOMER, force=True)

    db.customers.record_behavior(
        customer_id=CUSTOMER,
        action_type="order",
        action_data={"mode": "全面战场", "map_name": "零号大坝"},
        session_id="s-new",
    )
    second = service.run(CUSTOMER, force=True)

    assert second["processed"] == 1
    prefs = db.customers.get_preferences(CUSTOMER)
    assert any(row["preference_value"] == "全面战场" for row in prefs)


# ---------------------------------------------------------------------------
# 去重与冲突
# ---------------------------------------------------------------------------
def test_duplicate_preference_not_doubled(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    service.run(CUSTOMER, force=True)

    before = len(db.customers.get_preferences(CUSTOMER))

    # 再灌一批同样的行为（同 mode/escort/map/package）
    for index in range(MIN_SESSIONS):
        db.customers.record_behavior(
            customer_id=CUSTOMER,
            action_type="order",
            action_data={
                "mode": "烽火地带",
                "map_name": "长弓溪谷",
                "escort_name": "疾风",
                "package": "新客特惠累计单",
            },
            escort_id=1,
            session_id=f"dup-{index}",
        )
    result = service.run(CUSTOMER, force=True)

    after = len(db.customers.get_preferences(CUSTOMER))
    assert after == before          # 完全重复的不新增
    assert result["skipped"] > 0


def test_conflicting_value_counted(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    service.run(CUSTOMER, force=True)

    db.customers.record_behavior(
        customer_id=CUSTOMER,
        action_type="order",
        action_data={"mode": "全面战场"},
        session_id="s-conflict",
    )
    result = service.run(CUSTOMER, force=True)

    assert result["conflicts"] >= 1     # 同类型不同值 → 记冲突


# ---------------------------------------------------------------------------
# 任务锁
# ---------------------------------------------------------------------------
def test_lock_prevents_concurrent_run(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    lock_id = db.dream.try_lock(CUSTOMER)
    assert lock_id is not None

    result = service.run(CUSTOMER, force=True)
    assert result["status"] == STATUS_SKIPPED
    assert "任务锁" in result["reason"]


def test_stale_lock_is_reclaimed(service, db):
    """超过 TTL 的 running 视为死锁，应被自动释放。"""
    seed_behaviors(db, MIN_SESSIONS)
    run_id = db.dream.try_lock(CUSTOMER)

    # 手动把 started_at 拨到 1 小时前
    from db.models import DreamRun

    with db.session_manager.session_scope() as session:
        session.query(DreamRun).filter(DreamRun.id == run_id).update(
            {"started_at": time_config.now_naive() - timedelta(hours=1)}
        )

    assert db.dream.try_lock(CUSTOMER) is not None


# ---------------------------------------------------------------------------
# 历史与接口
# ---------------------------------------------------------------------------
def test_history_records_runs(service, db):
    seed_behaviors(db, MIN_SESSIONS)
    service.run(CUSTOMER, force=True)

    history = service.history(CUSTOMER)
    assert history and history[0]["status"] == STATUS_SUCCEEDED
    assert history[0]["checkpoint_id"] > 0


@pytest.mark.asyncio
async def test_api_status_and_run(monkeypatch, db):
    from api import dream as dream_api

    seed_behaviors(db, MIN_SESSIONS)
    service = DreamService(db=db)
    monkeypatch.setattr(dream_api, "_service", lambda: service)
    monkeypatch.setattr(dream_api, "_customer", lambda cid: CUSTOMER)

    status = await dream_api.status(customer_id=CUSTOMER)
    assert status.data["can_run"] is True

    result = await dream_api.run(dream_api.RunRequest(customer_id=CUSTOMER))
    assert result.data["status"] == STATUS_SUCCEEDED

    listing = await dream_api.runs(customer_id=CUSTOMER, limit=10)
    assert listing.data["runs"]

# ---------------------------------------------------------------------------
# 语义去重（向量相似度）
# ---------------------------------------------------------------------------
def test_semantic_dedupe_with_similar_value(service, db, monkeypatch):
    """「长弓溪谷」与「长弓溪谷地图」字符串不同，但语义相同 → 判为重复。"""

    def fake_embed(text, *args, **kwargs):
        # 只要共享"长弓溪谷"就映射到同一向量
        return [1.0, 0.0] if "长弓溪谷" in text else [0.0, 1.0]

    monkeypatch.setattr("services.text_embedding.embed_input", fake_embed)

    assert service._is_semantically_same("长弓溪谷", "长弓溪谷地图") is True
    assert service._is_semantically_same("长弓溪谷", "巴克什") is False


def test_semantic_dedupe_falls_back_without_embedding(service, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("no embedding")

    monkeypatch.setattr("services.text_embedding.embed_input", boom)
    # 没有向量时不能误判为重复
    assert service._is_semantically_same("长弓溪谷", "长弓溪谷地图") is False

def test_should_run_uses_business_timezone(service, db, monkeypatch):
    """回归：默认 now 必须取业务时区（北京时间 naive），不能用 datetime.now()。

    CI 跑在 UTC 上，用本地时间会比北京时间慢 8 小时，导致 24 小时间隔判断错误。
    """
    seed_behaviors(db, MIN_SESSIONS)
    service.run(CUSTOMER, force=True)

    from config.time_config import time_config

    # 把"业务现在"定在成功那一刻 +25 小时：应当允许再次沉淀
    last = service.state(CUSTOMER)["last_success"]
    finished = datetime.strptime(last["finished_at"], "%Y-%m-%d %H:%M:%S")
    monkeypatch.setattr(
        time_config, "now_naive", lambda: finished + timedelta(hours=25)
    )
    can_run, _ = service.should_run(CUSTOMER)
    assert can_run is True

    # 只过 1 小时则不允许
    monkeypatch.setattr(
        time_config, "now_naive", lambda: finished + timedelta(hours=1)
    )
    can_run, _ = service.should_run(CUSTOMER)
    assert can_run is False

# ---------------------------------------------------------------------------
# 冲突降权
# ---------------------------------------------------------------------------
def test_conflict_decays_old_preference(service, db):
    """同类型出现不同值时，旧偏好置信度要降 1（不是只记个数）。"""
    from config.settings import settings

    customer = settings.default_customer_id
    # 先手工把「烽火地带」的置信度堆到 2（真实链路里由 refresh_from_order 累加）
    db.customers.update_preference(customer, "mode", "烽火地带")
    db.customers.update_preference(customer, "mode", "烽火地带")

    def mode_scores():
        return {
            row["preference_value"]: row["confidence_score"]
            for row in db.customers.get_preferences(customer)
            if row["preference_type"] == "mode"
        }

    before = mode_scores()
    assert before["烽火地带"] == 2

    db.customers.record_behavior(
        customer_id=customer,
        action_type="order",
        action_data={"mode": "全面战场"},
        session_id="s-conflict",
    )
    result = service.run(customer, force=True)

    after = mode_scores()
    assert result["conflicts"] >= 1
    assert after["烽火地带"] == before["烽火地带"] - 1      # 旧值被降权
    assert after["全面战场"] == 1                           # 新值从 1 起算


def test_decay_has_floor(service, db):
    """置信度不能降到 1 以下。"""
    from config.settings import settings

    customer = settings.default_customer_id
    db.customers.update_preference(customer, "mode", "烽火地带")
    for _ in range(3):
        db.customers.decay_preference(customer, "mode", "烽火地带")

    scores = {
        row["preference_value"]: row["confidence_score"]
        for row in db.customers.get_preferences(customer)
        if row["preference_type"] == "mode"
    }
    assert scores["烽火地带"] == 1
