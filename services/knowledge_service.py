"""知识库服务：DB 持久化 + FAISS 向量检索 + 关键词降级。

要点：
1. **真余弦**：索引前做 L2 归一化，分数可解释
2. **懒重建**：增删改只打脏标记，检索前再重建，避免每次写都全量重建
3. **可降级**：没有 Embedding 凭据时退化为关键词匹配，服务照常可用
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional

from config.model_provider import is_embedding_configured
from db.db_router import DatabaseRouter, resolve_db

from .retrieval import BM25Index, build_reranker, rrf_fuse
from .retrieval.config import get_retrieval_config
from .text_embedding import (
    EmbeddingUnavailable,
    build_index,
    embed_input,
    search_index,
)

logger = logging.getLogger(__name__)


from .knowledge_seed import DEFAULT_KNOWLEDGE, OBSOLETE_MARKERS, RETIRED_MARKERS


class KnowledgeService:
    """知识库服务。"""

    def __init__(self, db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None):
        self.db_router = resolve_db(db, db_path)
        self.repo = self.db_router.knowledge
        self.index = None
        self.document_ids: List[int] = []
        self.initialized = False
        self.embedding_ready = False
        self._index_dirty = True

        # 混合检索的两个附加结构（与向量索引同生命周期）
        self._bm25: Optional[BM25Index] = None
        self._doc_cache: Dict[str, Dict[str, Any]] = {}
        self._reranker = None

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    async def initialize(self) -> bool:
        """初始化：种子数据 + 构建索引。返回索引是否可用。"""
        try:
            self._retire_legacy_pricing()
            self._retire_retired_entries()

            existing = self.repo.get_all_documents()
            if not existing:
                logger.info("知识库为空，写入默认套餐与规则")
                await self._seed_defaults()
            else:
                logger.info("从数据库加载 %s 条知识", len(existing))
                await self._seed_missing(existing)

            await self._build_index()
            self.initialized = True
            return self.index is not None
        except Exception as exc:
            logger.error("知识库初始化失败（将退化为关键词检索）: %s", exc)
            self.initialized = True
            self.embedding_ready = False
            return False

    async def _seed_defaults(self) -> None:
        for item in DEFAULT_KNOWLEDGE:
            embedding = self._try_embed(item["content"], item["keywords"])
            self.repo.add_document(
                content=item["content"],
                category=item["category"],
                keywords=item["keywords"],
                embedding=embedding,
            )

    def _retire_retired_entries(self) -> None:
        """下线已被业务取消的条目（如「加急」），精确按片段匹配。"""
        documents = self.repo.get_all_documents()
        retired = 0
        for doc in documents:
            content = doc.get("content") or ""
            if any(marker in content for marker in RETIRED_MARKERS):
                self.repo.delete_document(doc["id"], soft_delete=True)
                retired += 1
        if retired:
            logger.info("下线已取消的知识条目 %s 条", retired)

    def _retire_legacy_pricing(self) -> None:
        """一次性迁移：清掉旧计价口径，让知识库整体按新价目表重建。

        触发条件：库里还留着「按局计价」的旧条目（OBSOLETE_MARKERS 命中）。
        触发后会把「种子管理」的几个分类里**与当前种子内容不一致**的条目全部软下线，
        避免新旧口径并存、也避免同一知识出现两份措辞不同的副本。

        软删除，可在知识库里找回；且只在检测到旧口径时执行一次。
        """
        documents = self.repo.get_all_documents()
        if not any(
            marker in (doc.get("content") or "")
            for doc in documents
            for marker in OBSOLETE_MARKERS
        ):
            return

        managed_categories = {"套餐与价格", "服务规则", "玩法攻略", "风险告知", "营业与流程"}
        keep_contents = {item["content"] for item in DEFAULT_KNOWLEDGE}

        retired = 0
        for doc in documents:
            if doc["category"] not in managed_categories:
                continue
            if (doc.get("content") or "") in keep_contents:
                continue
            self.repo.delete_document(doc["id"], soft_delete=True)
            retired += 1
        logger.info("检测到旧计价口径，已下线 %s 条过期知识，将按新价目表重建", retired)

    async def _seed_missing(self, existing_documents: List[Dict[str, Any]]) -> None:
        """把代码里新增、但库里还没有的知识条目补进去（按内容判重，幂等）。

        业务规则会随需求演进（比如新增单护/双护、性别可选），
        老库不能只靠"空库才灌种子"——否则新规则永远进不去。
        """
        known_contents = {doc["content"] for doc in existing_documents}
        added = 0
        for item in DEFAULT_KNOWLEDGE:
            if item["content"] in known_contents:
                continue
            embedding = self._try_embed(item["content"], item["keywords"])
            self.repo.add_document(
                content=item["content"],
                category=item["category"],
                keywords=item["keywords"],
                embedding=embedding,
            )
            added += 1
        if added:
            logger.info("知识库补齐 %s 条新增条目", added)

    @staticmethod
    def _try_embed(content: str, keywords: Optional[List[str]] = None) -> Optional[List[float]]:
        if not is_embedding_configured():
            return None
        try:
            return embed_input(KnowledgeService._embed_text(content, keywords))
        except EmbeddingUnavailable:
            return None

    @staticmethod
    def _embed_text(content: str, keywords: Optional[List[str]] = None) -> str:
        # 把关键词一起编码，提升口语化提问的召回
        return f"{content} {' '.join(keywords or [])}".strip()

    # ------------------------------------------------------------------
    # 索引
    # ------------------------------------------------------------------
    async def _build_index(self) -> None:
        documents = self.repo.get_all_documents()
        if not documents:
            self.index = None
            self._index_dirty = False
            return

        vectors: List[List[float]] = []
        ids: List[int] = []
        for doc in documents:
            embedding = doc.get("embedding")
            if not embedding:
                embedding = self._try_embed(doc["content"], doc.get("keywords"))
                if embedding:
                    self.repo.update_document(doc["id"], embedding=embedding)
            if not embedding:
                continue
            vectors.append(embedding)
            ids.append(doc["id"])

        self.index = build_index(vectors)
        self.document_ids = ids
        self.embedding_ready = self.index is not None
        self._index_dirty = False

        # 稀疏索引覆盖**全部**知识（不只做过 embedding 的那些），
        # 所以没有 Embedding 凭据时，检索仍能靠 BM25 正常工作。
        self._doc_cache = {str(doc["id"]): doc for doc in documents}
        self._bm25 = BM25Index(
            [(str(doc["id"]), self._index_text(doc)) for doc in documents]
        )
        if self.index is not None:
            logger.info("向量索引就绪，共 %s 条（已归一化，内积=余弦）", len(ids))
        else:
            logger.warning("未能构建向量索引，检索将退化为关键词匹配")

    async def _ensure_index(self) -> None:
        if self._index_dirty:
            await self._build_index()

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # 检索：稠密 + 稀疏 → RRF → 重排
    # ------------------------------------------------------------------
    @staticmethod
    def _index_text(doc: Dict[str, Any]) -> str:
        """进稀疏索引的文本：正文 + 关键词。

        关键词是人工标注的"客户会怎么说"，把它们拼进索引文本能显著提升口语命中率
        （正文写"保底收益"，客户说"多少钱一单"，靠 keywords 里的"多少钱"命中）。
        """
        keywords = doc.get("keywords") or []
        return " ".join([doc.get("content") or "", " ".join(str(k) for k in keywords)])

    def _dense_ranked(self, query: str, limit: int, category: Optional[str]):
        """稠密召回：FAISS 归一化内积（= 余弦）。不可用时返回空，由稀疏兜底。"""
        if self.index is None or not self.embedding_ready:
            return []
        try:
            pairs = search_index(self.index, embed_input(query), limit)
        except EmbeddingUnavailable as exc:
            logger.warning("稠密检索不可用，本次仅用稀疏检索：%s", exc)
            return []

        ranked = []
        for score, idx in pairs:
            if idx >= len(self.document_ids):
                continue
            doc_id = str(self.document_ids[idx])
            doc = self._doc_cache.get(doc_id)
            if not doc or not doc.get("is_active"):
                continue
            if category and doc.get("category") != category:
                continue
            ranked.append((doc_id, float(score)))
        return ranked

    def _sparse_ranked(self, query: str, limit: int, category: Optional[str]):
        """稀疏召回：BM25。始终可用，是"没有 Embedding 也能用"的兜底。"""
        if self._bm25 is None:
            return []
        ranked = []
        for doc_id, score in self._bm25.search(query, limit):
            doc = self._doc_cache.get(doc_id)
            if not doc or not doc.get("is_active"):
                continue
            if category and doc.get("category") != category:
                continue
            ranked.append((doc_id, float(score)))
        return ranked

    def _get_reranker(self, config):
        """重排器懒加载：进程内只构建一次（模型加载很贵）。"""
        if self._reranker is None:
            self._reranker = build_reranker(config.rerank_mode, config.rerank_model)
            logger.info("检索重排器：%s", self._reranker.describe())
        return self._reranker

    def warm_reranker(self) -> str:
        """预热重排模型（冷加载 10~15 秒）。

        为什么要预热：模型加载放在第一次检索里，会让第一个客户的提问多等十几秒。
        服务启动后后台线程跑一次，客户就只会遇到已加载好的模型。
        """
        config = get_retrieval_config()
        reranker = self._get_reranker(config)
        # CrossEncoder 是懒加载的，真正把权重读进内存
        load = getattr(reranker, "_load", None)
        if callable(load):
            load()
        return reranker.describe()

    async def search(
        self, query: str, top_k: int = 3, category: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """混合检索：稠密 + 稀疏 → RRF 融合 → 重排 → 取 top_k。

        每一路都可以缺席：
        * 没有 Embedding 凭据 → 稠密为空，只用 BM25
        * 重排模型不可用 → 退化为词法重排，再不行就保留 RRF 顺序
        所以这个函数在任何配置下都返回结果或空列表，不会抛异常。
        """
        if not self.initialized:
            await self.initialize()
        await self._ensure_index()

        query = (query or "").strip()
        if not query:
            return []

        config = get_retrieval_config()
        limit = max(1, int(top_k or config.final_top_k))

        dense = self._dense_ranked(query, config.dense_top_k, category)
        sparse = self._sparse_ranked(query, config.sparse_top_k, category)
        if not dense and not sparse:
            return []

        channels = {}
        if dense:
            channels["dense"] = [doc_id for doc_id, _ in dense]
        if sparse:
            channels["sparse"] = [doc_id for doc_id, _ in sparse]

        fused = rrf_fuse(
            channels,
            k=config.rrf_k,
            weights=config.channel_weights(),
            top_n=max(config.fuse_top_k, limit),
        )

        # 重排只在融合后的候选集上做——这是 rerank 的正确用法：
        # 先用便宜的方法把 20 条缩到 12 条，再用贵的模型精算。
        candidates = [
            (hit.doc_id, self._index_text(self._doc_cache[hit.doc_id]))
            for hit in fused
            if hit.doc_id in self._doc_cache
        ]
        reranker = self._get_reranker(config)
        reranked = reranker.rerank(query, candidates, top_n=len(candidates))

        fused_map = {hit.doc_id: hit for hit in fused}
        results: List[Dict[str, Any]] = []
        for rank, (doc_id, rerank_score) in enumerate(reranked[:limit], start=1):
            doc = dict(self._doc_cache[doc_id])
            hit = fused_map[doc_id]
            channels_hit = hit.channels
            tag = channels_hit[0] if len(channels_hit) == 1 else "hybrid"
            if reranker.name != "none":
                tag = f"{tag}+rerank"

            doc["score"] = round(float(rerank_score), 4) if reranker.name != "none" else round(hit.score, 6)
            doc["rank"] = rank
            doc["match"] = tag
            doc["retrieval"] = {
                "channels": channels_hit,
                "dense_rank": hit.ranks.get("dense"),
                "sparse_rank": hit.ranks.get("sparse"),
                "rrf": round(hit.score, 6),
                "reranker": reranker.name,
                "rerank_score": round(float(rerank_score), 4) if reranker.name != "none" else None,
            }
            results.append(doc)

        return results

    def retrieval_status(self) -> Dict[str, Any]:
        """给 /healthz 和运维看的检索链路状态。"""
        config = get_retrieval_config()
        return {
            "dense_ready": bool(self.index is not None and self.embedding_ready),
            "sparse_ready": self._bm25 is not None,
            "sparse_documents": len(self._bm25) if self._bm25 is not None else 0,
            "reranker": self._reranker.describe() if self._reranker is not None else config.rerank_mode,
            "config": config.describe(),
        }

    # ------------------------------------------------------------------
    # 增删改
    # ------------------------------------------------------------------
    async def add_document(
        self, content: str, category: str, keywords: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        keywords = keywords or []
        embedding = self._try_embed(content, keywords)
        doc_id = self.repo.add_document(content, category, keywords, embedding)
        self._index_dirty = True
        return {"id": doc_id, "embedded": embedding is not None}

    async def update_document(
        self,
        doc_id: int,
        content: Optional[str] = None,
        category: Optional[str] = None,
        keywords: Optional[List[str]] = None,
    ) -> bool:
        current = self.repo.get_document(doc_id)
        if not current:
            return False

        fields: Dict[str, Any] = {}
        if content is not None:
            fields["content"] = content
        if category is not None:
            fields["category"] = category
        if keywords is not None:
            fields["keywords"] = keywords

        if "content" in fields or "keywords" in fields:
            final_content = fields.get("content", current["content"])
            final_keywords = fields.get("keywords", current.get("keywords") or [])
            embedding = self._try_embed(final_content, final_keywords)
            if embedding:
                fields["embedding"] = embedding

        ok = self.repo.update_document(doc_id, **fields)
        if ok:
            self._index_dirty = True
        return ok

    async def delete_document(self, doc_id: int, soft_delete: bool = True) -> bool:
        ok = self.repo.delete_document(doc_id, soft_delete)
        if ok:
            self._index_dirty = True
        return ok

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get_all_documents(self, include_inactive: bool = False) -> List[Dict[str, Any]]:
        return self.repo.get_all_documents(include_inactive)

    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        return self.repo.get_document(doc_id)

    def get_all_categories(self) -> List[str]:
        return self.repo.get_all_categories()

    def count(self) -> int:
        return self.repo.count_documents()

    def count_by_category(self) -> Dict[str, int]:
        return self.repo.count_by_category()

    def search_by_category(self, category: str) -> List[Dict[str, Any]]:
        return self.repo.search_by_category(category)


# ---------------------------------------------------------------------------
# 单例：知识库索引构建成本高（要把所有条目的向量加进 FAISS），
# 索引构建要把所有向量加进 FAISS，属于重操作，必须共享实例。
# ---------------------------------------------------------------------------
_knowledge_singleton: Optional["KnowledgeService"] = None
_knowledge_lock = threading.Lock()


def get_knowledge_service() -> "KnowledgeService":
    """进程内共享的知识库服务。"""
    global _knowledge_singleton
    if _knowledge_singleton is None:
        with _knowledge_lock:
            if _knowledge_singleton is None:
                _knowledge_singleton = KnowledgeService()
    return _knowledge_singleton


def reset_knowledge_service() -> None:
    """测试用：丢弃单例。"""
    global _knowledge_singleton
    with _knowledge_lock:
        _knowledge_singleton = None
