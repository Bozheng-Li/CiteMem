from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class NormalizedTurn:
    """物理剥离一切答案与证据标签后的最小不可变对话轮次。"""

    conversation_id: str
    session_id: str
    session_index: int  # 0-based 严格时序编号
    session_date: str  # 原始会话时间字符串，无日期数据集填 'Chunk_{session_index:04d}'
    turn_id: str  # 唯一主键，格式 '{session_id}::t{turn_idx:04d}'
    speaker: Literal["user", "assistant", "system", "document"]
    text: str  # 原始逐字文本
    token_count: int  # Qwen2.5-7B-Instruct 精确 token 数


@dataclass(frozen=True)
class IngestChunk:
    """流式盲写入分块（正文 <= 3072 tokens，跨 session 绝不混拼）。"""

    chunk_id: str  # 格式 '{conversation_id}::c{chunk_idx:04d}'
    conversation_id: str
    session_id: str
    session_index: int
    session_date: str
    turns: tuple[NormalizedTurn, ...]
    is_partial_turn: bool = False  # 仅当单轮 > 3072 tok 被切分时为 True
    char_span_start: int = 0
    char_span_end: int = 0
    body_tokens: int = 0  # 运行时断言 <= 3072


@dataclass(frozen=True)
class EvalGoldRecord:
    """物理隔离封存的离线评估金标，严禁被 ingestion / retrieval / answering 导入。"""

    question_id: str
    conversation_id: str
    dataset: Literal["longmemeval_s", "memoryagentbench", "locomo"]
    question_type: str
    is_abstention: bool
    question: str
    question_date: str
    reference_answers: tuple[str, ...]
    answer_session_ids: tuple[str, ...]
    gold_turn_ids: tuple[str, ...]


@dataclass(frozen=True)
class CatalogLine:
    """L2 会话时间线目录单行记录（只追加，不覆写）。"""

    session_index: int
    session_id: str
    session_date: str
    topic_tag: str  # 紧凑主题短语
    key_entities: tuple[str, ...]
    rendered_line: (
        str  # 格式 '[{session_id} | {session_date}] {topic_tag} ({entities})'
    )
    token_count: int  # 单行严格 <= 32 tokens


@dataclass(frozen=True)
class CitationIndexEntry:
    """L1 可引证索引条目（修订或归档均保留旧记录，构建可追溯链）。"""

    memory_id: str  # 唯一版本 ID，如 'm_0012_v2'
    logical_slot_id: str  # 同一演进/累加链共享的逻辑槽 ID，如 'slot_0012'
    source_turn_ids: tuple[str, ...]  # 强校验存在于 VerbatimArchive 中
    source_chunk_id: str
    session_id: str
    session_index: int
    session_date: str
    cue: str  # 检索路由线索文本（<= 64 tokens）
    event_time_resolved: Optional[str]  # 解析后的具体事件日期/区间字符串，未知为 None
    embedding: tuple[float, ...]  # 256 维 L2 归一化向量
    relation_mode: Literal["root", "supersede", "accumulate"] = "root"
    parent_memory_id: Optional[str] = None
    child_memory_ids: tuple[str, ...] = ()
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    status: Literal["active", "superseded", "archived"] = "active"
    origin_mode: Literal[
        "citemem_explicit", "agemem_native_implicit", "external_plugin"
    ] = "citemem_explicit"


@dataclass(frozen=True)
class DereferencedSpan:
    """解引用产出的标准局部会话原文窗口。"""

    session_id: str
    session_index: int
    session_date: str
    center_turn_ids: tuple[str, ...]  # 直接命中的核心轮次（100% 完整保留）
    included_turn_ids: tuple[str, ...]  # 合并同 session 相邻窗口后的轮次列表
    neighbor_clipped_turn_ids: tuple[
        str, ...
    ]  # 因单轮 > 256 tok 被软裁剪的非中心邻居轮次
    lineage_note: str  # 若命中条目存在 supersede/accumulate 链，附一行历史演进注记
    rendered_text: str  # 带 '[Session {session_id} | {session_date}]' 头的标准渲染文本
    token_count: int


@dataclass(frozen=True)
class EvidenceBundle:
    """整道题累计送入或展示给答题模型的原文证据包（硬约束 total_tokens <= 4096）。"""

    question_id: str
    spans: tuple[DereferencedSpan, ...]
    total_tokens: int  # 严格断言 <= 4096
    covered_session_ids: tuple[str, ...]
    all_center_turn_ids: tuple[str, ...]
    all_included_turn_ids: tuple[str, ...]


@dataclass(frozen=True)
class ToolStepTrace:
    """单步模型输出与工具执行完整轨迹（供审计与 RL 经验构造）。"""

    phase: Literal["ingest", "query"]
    episode_id: str  # chunk_id 或 question_id
    step_idx: int
    prompt_tokens: int
    completion_tokens: int
    raw_response: str
    think_text: str
    action_type: Literal["tool_call", "final_answer", "malformed"]
    parsed_calls: tuple[dict, ...]
    call_outcomes: tuple[dict, ...]  # 含 valid: bool, error_code: str|None, output: str
    latency_ms: float


class ToolError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class PackTarget:
    turn_ids: tuple[str, ...]
    memory_id: Optional[str] = None
    lineage_note: str = ""


@dataclass(frozen=True)
class CandidateCard:
    memory_id: Optional[str]
    session_id: str
    session_date: str
    event_time: Optional[str]
    relation_chain_hint: str
    turn_ids: tuple[str, ...]
    token_cost_estimate: int
    cue: str

    def target(self):
        return PackTarget(self.turn_ids, self.memory_id, self.relation_chain_hint)


@dataclass(frozen=True)
class AnswerPrediction:
    question_id: str
    answer: str
    abstain: bool
    cited_turn_ids: tuple[str, ...] = ()
    cited_dates: tuple[str, ...] = ()
    error: Optional[str] = None


@dataclass(frozen=True)
class EnvStepResult:
    done: bool
    trace: ToolStepTrace
    observation: str
