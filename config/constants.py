"""全局常量与枚举。

本模块只放纯数据：状态枚举、业务字典、允许的状态迁移。
不放任何可变全局状态——进程内全局既不能跨进程共享，也没有清理机制。
"""

from enum import Enum


# ---------------------------------------------------------------------------
# 会话状态（对应 Task Classification Agent 的三个处理态）
# ---------------------------------------------------------------------------
class StateEnum(Enum):
    CLASSIFY = "classify"
    ORDER = "order"
    CONSULT = "consult"
    OTHER = "other"


class SharedState:
    """单会话共享状态容器，由 StateManager 持有。"""

    def __init__(self):
        self.value = StateEnum.CLASSIFY


# ---------------------------------------------------------------------------
# 任务类型（TaskClassifier 的输出，必须与提示词里的候选值一致）
# ---------------------------------------------------------------------------
class TaskType(str, Enum):
    ORDER = "order"          # 约局下单
    CONSULT = "query"        # 套餐 / 规则 / 攻略咨询
    AFTERSALE = "aftersale"  # 改约 / 补局 / 退款 / 投诉
    OTHER = "other"

    @classmethod
    def values(cls) -> set:
        return {item.value for item in cls}


# 允许被路由到"约局 Agent"的任务：售后问题同样走订单链路处理
ROUTABLE_TO_ORDER_AGENT = {TaskType.ORDER.value, TaskType.AFTERSALE.value}


# ---------------------------------------------------------------------------
# 订单状态机
# ---------------------------------------------------------------------------
class OrderStatus(str, Enum):
    PENDING = "pending"          # 待确认（已报价，未付定金）
    DISPATCHED = "dispatched"    # 已派单（定金到位，护航员档期已锁）
    ONGOING = "ongoing"          # 进行中（已开局）
    COMPLETED = "completed"      # 已完成
    CANCELLED = "cancelled"      # 已取消
    AFTERSALE = "aftersale"      # 售后中


# 合法的状态迁移表：下游只能沿这里走，杜绝"已完成又改回待确认"这类脏数据
ORDER_TRANSITIONS = {
    OrderStatus.PENDING.value: {OrderStatus.DISPATCHED.value, OrderStatus.CANCELLED.value},
    OrderStatus.DISPATCHED.value: {
        OrderStatus.ONGOING.value,
        OrderStatus.CANCELLED.value,
        OrderStatus.AFTERSALE.value,
    },
    OrderStatus.ONGOING.value: {OrderStatus.COMPLETED.value, OrderStatus.AFTERSALE.value},
    OrderStatus.COMPLETED.value: {OrderStatus.AFTERSALE.value},
    OrderStatus.AFTERSALE.value: {OrderStatus.COMPLETED.value, OrderStatus.CANCELLED.value},
    OrderStatus.CANCELLED.value: set(),
}

ORDER_STATUS_LABELS = {
    OrderStatus.PENDING.value: "待确认",
    OrderStatus.DISPATCHED.value: "已派单",
    OrderStatus.ONGOING.value: "进行中",
    OrderStatus.COMPLETED.value: "已完成",
    OrderStatus.CANCELLED.value: "已取消",
    OrderStatus.AFTERSALE.value: "售后中",
}


class DepositStatus(str, Enum):
    UNPAID = "unpaid"
    PAID = "paid"
    REFUNDED = "refunded"


# ---------------------------------------------------------------------------
# 玩法与套餐
# ---------------------------------------------------------------------------
class GameMode(str, Enum):
    HAZARD = "烽火地带"    # 撤离玩法，带物资出局
    WARFARE = "全面战场"   # 大战场团战，有排位


class PackageType(str, Enum):
    """套餐类型。

    烽火地带的套餐按**保底收益（W）**计价，对应真实价目表的几类单；
    全面战场没有哈夫币产出，不做自助报价，转人工（`RANK_UP`）。
    """

    # 烽火地带（按 W 计价）
    NEW_CUSTOMER = "新客特惠累计单"
    SINGLE_BET = "单局赌约单"
    CLEAR_MAP = "清图单"
    PRISON = "监狱单"
    RED_GAMBLE = "特色赌红单"
    STREAK = "连撤赌约单"

    # 全面战场（无人报价，转人工）
    RANK_UP = "排位冲段"


# 按保底收益（W）计价的套餐
W_PRICED_PACKAGES = {
    PackageType.NEW_CUSTOMER.value,
    PackageType.SINGLE_BET.value,
    PackageType.CLEAR_MAP.value,
    PackageType.PRISON.value,
    PackageType.RED_GAMBLE.value,
    PackageType.STREAK.value,
}


# 护航员价格档位 → 计价系数
ESCORT_TIER_COEF = {
    "普通": 1.0,
    "精英": 1.25,
    "明星": 1.6,
}

ESCORT_TIER_LABELS = list(ESCORT_TIER_COEF.keys())

# 一个订单最多几位护航员（单护 / 双护）
MAX_ESCORTS_PER_ORDER = 2
ESCORT_COUNT_LABELS = {1: "单护", 2: "双护"}

# 护航员性别（客户可指定）
ESCORT_GENDERS = ("男", "女")

# 护航员在线状态
class EscortStatus(str, Enum):
    ONLINE = "online"      # 可接单
    BUSY = "busy"          # 满负荷（已达并发上限）
    OFFLINE = "offline"    # 离线 / 请假


# 客户行为类型
class BehaviorAction(str, Enum):
    ORDER = "order"
    CONSULT = "consultation"
    CANCEL = "cancel"
    AFTERSALE = "aftersale"


# 面向客户的回答上限。
#
# 注意：这不等于"回答 400 token"。**推理模型（qwen3.x / o1 系）的思维链也计入
# max_tokens**，实测 qwen3.7-plus 回答一句"双护多少钱"要烧 600~850 个 reasoning
# token，再输出约 100 个 token 的正文。给 400 会变成"想完了没话可说"——
# 接口 200、content 为空。所以这里按"思维链 + 正文"的总量给足余量。
CONSULT_MAX_TOKENS = 400

# ReAct 调度台：最多想几步就收手。
# 4 步覆盖"查画像 → 查规则 → 推进约局 → 收尾"这种典型组合；
# 再多基本可以判定模型在打转，继续调只会烧钱。
REACT_MAX_STEPS = 4
# 规划器单步输出上限：Final Answer 面向客户不超过 120 字，400 足够
REACT_MAX_TOKENS = 400

# 回填给模型的 Observation 截断长度（完整内容仍会展示给客户，只是提示词里截短）
REACT_OBSERVATION_MAX_CHARS = 800

# 营业时段（小时，左闭右开）——护航工作室夜间是高峰
BUSINESS_HOURS = (12, 26)  # 12:00 至次日 02:00

# 改约免手续费的分界线（小时）
FREE_RESCHEDULE_HOURS = 2
