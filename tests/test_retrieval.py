"""检索链路测试：分词 → BM25 → RRF → 重排。

全部离线、确定性：不依赖 embedding 服务，也不依赖重排模型权重。
"""

import pytest

from services.retrieval import BM25Index, build_reranker, rrf_fuse, tokenize
from services.retrieval.fusion import FusedHit
from services.retrieval.rerank import LexicalReranker, NullReranker
from services.retrieval.tokenizer import normalize, unique_tokens


# ---------------------------------------------------------------------------
# 分词
# ---------------------------------------------------------------------------
def test_tokenize_chinese_bigrams_without_unigrams():
    tokens = tokenize("保底撤离")
    assert "保底" in tokens and "撤离" in tokens
    # 单字不再入索引：否则「量子力学」会靠「力」「学」误命中
    assert "保" not in tokens


def test_tokenize_ascii_and_numbers():
    tokens = tokenize("1000W 保底")
    assert "1000w" in tokens          # 归一化为小写
    assert "保底" in tokens


def test_tokenize_fullwidth_normalized():
    assert normalize("１０００Ｗ") == "1000w"
    assert tokenize("ＡＢＣ") == ["abc"]


def test_tokenize_single_char_run_kept():
    """单字查询没有二元组可用，保留单字兜底。"""
    assert tokenize("价") == ["价"]


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("   ") == []
    assert unique_tokens("") == []


def test_unique_tokens_dedupes():
    tokens = unique_tokens("保底保底撤离")
    assert len(tokens) == len(set(tokens))


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
DOCS = [
    ("1", "保底撤离是按局计费的套餐，一局 42 元。关键词：保底 撤离 价格"),
    ("2", "上号代打存在封号风险，账号价值高时建议语音带队。关键词：上号 封号 风险"),
    ("3", "双护是价目表基准价，单护按 70%。关键词：双护 单护 价格"),
]


def test_bm25_hits_relevant_document():
    index = BM25Index(DOCS)
    hits = index.search("保底撤离多少钱一局")
    assert hits
    assert hits[0][0] == "1"
    assert hits[0][1] > 0


def test_bm25_returns_empty_for_unrelated_query():
    """不相干的查询必须返回空，而不是「全库 0 分排序」。"""
    index = BM25Index(DOCS)
    assert index.search("量子力学波函数") == []


def test_bm25_length_normalization():
    """同样命中一次，短文档应该得分更高（BM25 的 b 参数作用）。"""
    index = BM25Index(
        [
            ("short", "封号"),
            ("long", "封号 " + "无关内容 " * 50),
        ]
    )
    hits = index.search("封号")
    assert hits[0][0] == "short"


def test_bm25_idf_prefers_rare_terms():
    """稀有词比常见词权重高。"""
    index = BM25Index(
        [
            ("a", "价格 价格 价格 曼德尔砖"),
            ("b", "价格 价格"),
            ("c", "价格"),
        ]
    )
    hits = index.search("曼德尔砖")
    assert hits and hits[0][0] == "a"


def test_bm25_empty_index():
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("任意") == []


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------
def test_rrf_merges_two_channels():
    fused = rrf_fuse({"dense": ["a", "b", "c"], "sparse": ["c", "a", "d"]})

    assert [hit.doc_id for hit in fused] == ["a", "c", "b", "d"]
    # 两路都命中的，分数必然高于只命中一路的
    assert fused[0].score > fused[-1].score
    assert fused[0].ranks == {"dense": 1, "sparse": 2}


def test_rrf_channel_label():
    fused = rrf_fuse({"dense": ["a"], "sparse": ["a"]})
    assert fused[0].channels == ["dense", "sparse"]


def test_rrf_weights_can_override_order():
    channels = {"dense": ["a", "b", "c"], "sparse": ["c", "a", "d"]}
    baseline = rrf_fuse(channels)
    assert baseline[0].doc_id == "a"

    boosted = rrf_fuse(channels, weights={"sparse": 3.0})
    assert boosted[0].doc_id == "c"


def test_rrf_single_channel_keeps_order():
    fused = rrf_fuse({"sparse": ["x", "y", "z"]})
    assert [hit.doc_id for hit in fused] == ["x", "y", "z"]


def test_rrf_zero_weight_drops_channel():
    fused = rrf_fuse({"dense": ["a"], "sparse": ["b"]}, weights={"dense": 0})
    assert [hit.doc_id for hit in fused] == ["b"]


def test_rrf_top_n_and_determinism():
    channels = {"dense": ["a", "b"], "sparse": ["b", "a"]}
    first = rrf_fuse(channels, top_n=10)
    second = rrf_fuse(channels, top_n=10)
    assert [h.doc_id for h in first] == [h.doc_id for h in second]

    assert len(rrf_fuse(channels, top_n=1)) == 1


def test_rrf_empty_channels():
    assert rrf_fuse({}) == []
    assert rrf_fuse({"dense": []}) == []


def test_fused_hit_to_dict():
    hit = FusedHit(doc_id="a", score=0.5, ranks={"dense": 1})
    assert hit.to_dict()["ranks"] == {"dense": 1}


# ---------------------------------------------------------------------------
# 重排
# ---------------------------------------------------------------------------
def test_lexical_reranker_reorders_by_coverage():
    candidates = [
        ("weak", "双护 相关内容"),          # 只命中 1 个
        ("strong", "双护 价格 单护 保底"),   # 命中多个
    ]
    ordered = LexicalReranker().rerank("双护价格", candidates)
    assert ordered[0][0] == "strong"


def test_null_reranker_keeps_order():
    candidates = [("a", "x"), ("b", "y")]
    assert NullReranker().rerank("q", candidates) == [("a", 0.0), ("b", 0.0)]


def test_build_reranker_off_and_lexical():
    assert isinstance(build_reranker("off"), NullReranker)
    assert isinstance(build_reranker("lexical"), LexicalReranker)


def test_build_reranker_auto_skips_rerank_without_model():
    """auto 模式在没有 CrossEncoder 时选择「不重排」，而不是用词法硬排。

    理由：词法重排处理不了同义改写，实测会把正确结果挤下去。
    """
    reranker = build_reranker("auto")
    assert reranker.name in {"none", "cross-encoder"}


def test_build_reranker_cross_degrades_to_lexical():
    """明确要 cross 时，最少也要退到词法重排（而不是完全不排）。"""
    reranker = build_reranker("cross")
    assert reranker.name in {"lexical", "cross-encoder"}


# ---------------------------------------------------------------------------
# 端到端（无 embedding 分支）
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_hybrid_pipeline_without_embedding(db, monkeypatch):
    from services.knowledge_service import KnowledgeService

    monkeypatch.setattr(
        "services.knowledge_service.is_embedding_configured", lambda: False
    )
    service = KnowledgeService(db=db)
    await service.initialize()

    results = await service.search("上号代打会不会封号")
    assert results
    top = results[0]
    assert "sparse" in top["match"]
    assert top["retrieval"]["channels"] == ["sparse"]
    assert top["retrieval"]["reranker"] in {"lexical", "cross-encoder", "none"}

    status = service.retrieval_status()
    assert status["dense_ready"] is False
    assert status["sparse_ready"] is True
    assert status["sparse_documents"] > 0


@pytest.mark.asyncio
async def test_category_filter_applies_in_pipeline(db, monkeypatch):
    from services.knowledge_service import KnowledgeService

    monkeypatch.setattr(
        "services.knowledge_service.is_embedding_configured", lambda: False
    )
    service = KnowledgeService(db=db)
    await service.initialize()

    results = await service.search("封号", category="风险告知")
    assert results
    assert all(doc["category"] == "风险告知" for doc in results)
