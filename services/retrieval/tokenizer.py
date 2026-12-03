"""中文分词：不引入 jieba 的最小方案。

为什么需要
----------
BM25 是**词**级别的算法，中文没有空格，直接按空格切会把整句当一个词，
结果就是"永远不命中"。

为什么不装 jieba
---------------
多一个词典依赖、多一份启动开销，而这个语料（客服问答、套餐规则）
真正需要匹配的是**专有名词与数字**：`保底`、`撤离`、`双护`、`1000W`、`65W`。
字符二元组（bigram）对这类词命中率已经很好，且零依赖、可预测。

切分策略（两路并用，召回优先但不要噪声）
------------------------------------------
1. **ASCII 词/数字**：`bm25`、`1000w`、`65w`、`s6` —— 专有名词与金额
2. **汉字二元组**：`保底`、`底撤`、`撤离` —— 主要信号
3. **汉字三元组**（仅对 ≥4 字的连续段）：`绝密双`、`密双护` —— 提升长词组区分度

**故意不索引单字**。曾经索引过，结果"量子力学波函数"这种完全不相干的查询
会因为命中了"力""学"这类单字而返回一堆结果——单字的 IDF 再高也是噪声。
单个汉字的查询（比如只打一个"价"）会走 `len(run) == 1` 的兜底分支。
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

# ASCII 词、数字、以及带单位的数字（1000w / 1.5亿 里的 1.5）
_ASCII_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

# 连续汉字段
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def normalize(text: str) -> str:
    """全角转半角、转小写、合并空白。

    客服话术里常见全角数字（１０００Ｗ）与全角标点，
    不归一化会导致同一实体被切成两套 token。
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    return text.lower()


def tokenize(text: str) -> List[str]:
    """把一句话切成可入倒排索引的 token 列表（含重复，供词频统计）。"""
    normalized = normalize(text)
    if not normalized:
        return []

    tokens: List[str] = []

    for match in _ASCII_TOKEN.finditer(normalized):
        tokens.append(match.group())

    for run in _CJK_RUN.findall(normalized):
        if len(run) == 1:
            # 单字查询（"价""砖"）没有二元组可用，直接收单字
            tokens.append(run)
            continue
        # 二元组：主要语义信号
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        # 三元组只对较长的段生成，避免索引膨胀（"绝密双护" -> 绝密双、密双护）
        if len(run) >= 4:
            tokens.extend(run[i : i + 3] for i in range(len(run) - 2))

    return tokens


def unique_tokens(text: str) -> List[str]:
    """去重后的 token（用于打分时按"覆盖了几个不同词"计分）。"""
    seen = set()
    out = []
    for token in tokenize(text):
        if token not in seen:
            seen.add(token)
            out.append(token)
    return out
