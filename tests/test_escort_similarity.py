"""护航员专长相似度测试：Embedding 路径与词面降级路径。"""

import pytest

from services import escort_similarity
from services.escort_similarity import (
    build_profile_text,
    build_query_text,
    rank_escorts,
)
from services.text_embedding import EmbeddingUnavailable

ESCORTS = [
    {
        "id": 1,
        "name": "疾风",
        "gender": "男",
        "modes": ["烽火地带"],
        "maps": ["零号大坝", "长弓溪谷"],
        "play_style": "稳健推进，擅长带新人",
        "tier": "精英",
        "rank_tier": "传奇",
    },
    {
        "id": 2,
        "name": "夜鹰",
        "gender": "女",
        "modes": ["烽火地带"],
        "maps": ["巴克什"],
        "play_style": "激进对枪",
        "tier": "明星",
        "rank_tier": "传奇",
    },
]


# ---------------------------------------------------------------------------
# 文本拼装
# ---------------------------------------------------------------------------
def test_profile_text_contains_skills():
    text = build_profile_text(ESCORTS[0])
    assert "疾风" in text
    assert "长弓溪谷" in text
    assert "稳健推进" in text
    assert "男性" not in text        # 只是拼接，不做性别改写
    assert "性别男" in text


def test_query_text_composes_requirement():
    text = build_query_text(mode="烽火地带", map_name="长弓溪谷", requirement="稳一点")
    assert "烽火地带" in text and "长弓溪谷" in text and "稳一点" in text


def test_query_text_default_when_empty():
    assert build_query_text() == "护航"


# ---------------------------------------------------------------------------
# 无 Embedding：词面降级
# ---------------------------------------------------------------------------
def test_rank_falls_back_to_lexical(monkeypatch):
    def unavailable(*args, **kwargs):
        raise EmbeddingUnavailable("no key")

    monkeypatch.setattr(escort_similarity, "embed_input", unavailable)

    ranked = rank_escorts("烽火地带 长弓溪谷 稳健 带新人", ESCORTS)

    assert ranked[0]["name"] == "疾风"          # 与查询词面更接近
    assert ranked[0]["similarity_method"] == "lexical"
    assert ranked[0]["similarity"] > ranked[-1]["similarity"]


def test_rank_respects_exclude_and_top_n(monkeypatch):
    monkeypatch.setattr(
        escort_similarity, "embed_input", lambda *a, **k: (_ for _ in ()).throw(EmbeddingUnavailable())
    )
    ranked = rank_escorts("烽火地带", ESCORTS, top_n=1, exclude_ids=[1])
    assert len(ranked) == 1
    assert ranked[0]["name"] == "夜鹰"


def test_rank_empty_candidates(monkeypatch):
    monkeypatch.setattr(
        escort_similarity, "embed_input", lambda *a, **k: (_ for _ in ()).throw(EmbeddingUnavailable())
    )
    assert rank_escorts("烽火地带", []) == []


# ---------------------------------------------------------------------------
# 有 Embedding：余弦路径
# ---------------------------------------------------------------------------
def test_rank_uses_embedding_when_available(monkeypatch):
    """用固定的伪向量验证走的是余弦而不是词面。"""

    def fake_embed(text, *args, **kwargs):
        # 含"长弓溪谷" -> 向量偏向第一维；含"巴克什" -> 偏向第二维
        if "长弓溪谷" in text:
            return [1.0, 0.0]
        if "巴克什" in text:
            return [0.0, 1.0]
        return [0.5, 0.5]

    monkeypatch.setattr(escort_similarity, "embed_input", fake_embed)

    ranked = rank_escorts("长弓溪谷", ESCORTS)

    assert ranked[0]["name"] == "疾风"
    assert ranked[0]["similarity_method"] == "embedding"
    assert ranked[0]["similarity"] > 0.9


def test_cosine_handles_dimension_mismatch():
    assert escort_similarity._cosine([1.0, 0.0], [1.0]) == 0.0


@pytest.mark.parametrize("text", ["", "   "])
def test_lexical_score_handles_blank(text):
    assert escort_similarity._lexical_score(text, "任意专长") == 0.0
