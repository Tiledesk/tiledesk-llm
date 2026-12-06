import datetime
from enum import IntEnum
from typing import Dict, Optional, List, Union, Any, TYPE_CHECKING, Literal

from pydantic import (
    BaseModel,
    Field,
    SecretStr,
    field_validator,
    RootModel,
    model_validator,
    computed_field,
)
from langchain_mcp_adapters.client import MultiServerMCPClient

from tilellm.models.base import AWSAuthentication, ServerConfig, _redact_url
from tilellm.models.crawl import CrawlDepth, CrawlFileType, CrawlPages
from tilellm.models.document_type import DocumentType
from tilellm.models.embedding import LlmEmbeddingModel, EmbeddingModel
from tilellm.models.schemas.multimodal_content import MultimodalContent
from tilellm.models.schemas.general_schemas import ReasoningConfig
from tilellm.models.vector_store import Engine

if TYPE_CHECKING:
    from tilellm.models.chat import ChatEntry


class SituatedContextConfig(BaseModel):
    """Configuration for the dedicated LLM used by Contextual Retrieval (situated context).
    Allows using a different/cheaper LLM for context generation than the main indexing LLM.

    Example providers: openai, anthropic, google, groq, openrouter, vllm (local), ollama (local)
    """

    enable: bool = Field(
        default=False, description="Enable Contextual Retrieval for this ingestion"
    )
    provider: str = Field(
        default="openai",
        description="LLM provider: openai|anthropic|google|groq|openrouter|vllm|ollama",
    )
    model: Optional[str] = Field(
        default=None, description="Chat model name (e.g. gpt-4o-mini, claude-haiku)"
    )
    api_key: Optional[SecretStr] = Field(
        default=None, description="API key for the LLM provider"
    )
    url: Optional[str] = Field(
        default=None,
        description="Custom endpoint URL (for vLLM / Ollama local deployments)",
    )
    provider_routing: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "OpenRouter only: which upstream providers may serve this model and in what "
            "order, e.g. {\"order\": [\"azure\", \"openai\"], \"allow_fallbacks\": true, "
            "\"sort\": \"price\"}. Forwarded as the request's \"provider\" block."
        ),
    )
    temperature: float = Field(default=0.0)
    max_tokens: int = Field(default=256)
    profile: Optional[str] = Field(default=None, description="Name of a predefined situated context profile (YAML file in shared/profiles/situated_context/)")
    custom_prompt: Optional[str] = Field(default=None, description="Override the default situating prompt with a custom one. Use {doc_context} and {chunk_text} placeholders.")
    metadata_extraction_prompt: Optional[str] = Field(
        default=None,
        description=(
            "When set, the situated-context LLM call also extracts structured metadata. "
            "The LLM must return a JSON object with two keys: "
            "'context' (the situating sentence) and 'metadata' (a flat dict of extracted fields). "
            "Available placeholders: {doc_context}, {chunk_text}, {col_names}, {source}, {element_type}. "
            "Use a domain-specific prompt (e.g. 'pa_italiana' profile) or write your own. "
            "The extracted metadata is merged directly into each chunk's doc.metadata."
        ),
    )
    metadata_only: bool = Field(
        default=False,
        description=(
            "When True, keep extracting/merging metadata (act_type, topics, ...) but do NOT "
            "prepend the situating sentence to each chunk's page_content. Same single LLM call, "
            "no cost change — only useful together with 'profile'/'metadata_extraction_prompt'. "
            "Use when a downstream pipeline reads page_content directly (e.g. lgraph entity "
            "extraction) and the prepended sentence would pollute it."
        ),
    )


class TableOptions(BaseModel):
    """Configuration for HTML/markdown table handling during web-page ingestion.

    Tables extracted from web pages (``element_type=table`` documents) bypass the
    generic recursive splitter and are routed through a dedicated chunker that
    preserves row/column alignment.
    """
    enable: bool = Field(default=True, description="Enable dedicated table handling; when False tables pass through the generic splitter.")
    strategy: Literal["atomic", "per_row", "adaptive"] = Field(
        default="adaptive",
        description=(
            "Chunking strategy for tables. "
            "'atomic' = one chunk per table. "
            "'per_row' = one chunk per row with header repeated. "
            "'adaptive' = atomic if size <= max_table_chars, otherwise split by row groups."
        ),
    )
    max_table_chars: int = Field(default=8000, description="Size threshold (chars) for the adaptive strategy.")
    header_repeat: bool = Field(default=True, description="Repeat the header row in every sub-chunk when splitting large tables.")


class TEIConfig(BaseModel):
    provider: Literal["tei"] = "tei"
    name: str
    api_key: Optional[SecretStr] | None = None
    url: Optional[str] = Field(default_factory=lambda: "")
    custom_headers: Optional[Dict[str, Any]] = None


class PineconeRerankerConfig(BaseModel):
    provider: Literal["pinecone"] = "pinecone"
    api_key: SecretStr
    name: str = Field(default="bge-reranker-v2-m3")
    top_n: Optional[int] = Field(default=None)
    rank_fields: Optional[List[str]] = Field(default_factory=lambda: ["chunk_text"])
    parameters: Optional[Dict[str, Any]] = Field(
        default_factory=lambda: {"truncate": "END"}
    )


class CacheConfig(BaseModel):
    """Granular toggles for each cache layer.

    L1 — exact response cache (Redis key = sha256(question))
    L2 — semantic response cache (cosine similarity on stored embeddings)
    L4 — embedding cache (text → vector wrapper around the embedding model)
    """
    L1: bool = Field(default=False, description="Exact-match response cache")
    L2: bool = Field(default=False, description="Semantic response cache (cosine similarity)")
    L4: bool = Field(default=False, description="Embedding cache (text → vector)")

    @property
    def any_response_level(self) -> bool:
        return self.L1 or self.L2


class ScrapeType(IntEnum):
    """Web-page scraping strategy used by get_content_by_url."""
    UNSTRUCTURED = 0       # Trafilatura + UnstructuredURLLoader fallback
    FULL_TEXT = 1          # Extract all raw text
    PLAYWRIGHT_BS4 = 2     # Playwright + BS4 element selection
    CHROMIUM_TEXT = 3      # AsyncChromiumLoader, text transform
    CHROMIUM_BS4 = 4       # AsyncChromiumLoader + BS4 element selection
    PLAYWRIGHT_BS4_CLASS = 5  # Playwright + BS4 class selection


# Added when the caller sends no user-agent; type=crawl replaces it with its own bot name.
DEFAULT_BROWSER_USER_AGENT = "Mozilla/5.0 AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36"


class ItemSingle(BaseModel):
    id: str
    source: str | None = None
    type: Optional[DocumentType] = Field(
        default=None,
        description=(
            "Document type for ingestion routing. "
            "Accepted values: auto, url, pdf, docx, txt, md, xlsx, xls, csv, regex_custom, crawl. "
            "Omit or pass 'auto' to let the system detect the format automatically "
            "from magic bytes, file extension, or URL heuristics."
        ),
    )
    content: str | None = None
    hybrid: Optional[bool] = Field(default=False)
    hybrid_batch_size: Optional[int] = Field(default=10)
    doc_batch_size: Optional[int] = Field(default=100)
    sparse_encoder: Union[str, TEIConfig, None] = Field(
        default="auto"
    )  # auto|splade|bge-m3|bm25 or TEIConfig; auto: Qdrant collection decides (bm25 when new), elsewhere splade
    gptkey: SecretStr | None = None
    scrape_type: ScrapeType = Field(default=ScrapeType.UNSTRUCTURED)
    embedding: Union[str, LlmEmbeddingModel] = Field(default="text-embedding-3-small")
    browser_headers: Dict[str, str] = Field(
        default_factory=lambda: {"user-agent": DEFAULT_BROWSER_USER_AGENT}
    )
    namespace: str | None = None
    tags: Optional[List[str]] = None
    webhook: Optional[str] = Field(default=None)
    semantic_chunk: Optional[bool] = Field(default=False)
    debug: bool = Field(
        default=False,
        description="Se true, include il blocco 'token_usage' (embedding + situated_context) nella risposta di ingestion.",
    )
    breakpoint_threshold_type: Optional[str] = Field(default="percentile")
    chunk_size: int = Field(default_factory=lambda: 1000)
    chunk_overlap: int = Field(default_factory=lambda: 400)
    chunk_regex: Optional[str] = None
    max_depth: CrawlDepth = Field(
        default=3,
        description="type=crawl only: link levels followed from the start page (0 = start page only).",
    )
    max_pages: CrawlPages = Field(
        default=50,
        description="type=crawl only: maximum number of pages fetched.",
    )
    ignore_robots: bool = Field(
        default=False,
        description="type=crawl only: true skips the site's robots.txt rules.",
    )
    crawl_file_types: List[CrawlFileType] = Field(
        default_factory=lambda: ["pdf", "docx"],
        description="type=crawl only: linked files of these types are indexed too (recognised by "
        "Content-Type, not by extension); each counts as a page. [] = HTML pages only.",
    )
    parameters_scrape_type_4: Optional[Any] = (
        None  # Will be importing ParametersScrapeType4
    )
    engine: Engine
    use_ocr: bool = Field(
        default=False,
        description="Whether to use OCR for PDF processing (routes to Advanced PDF pipeline).",
    )
    pdf_options: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Opzioni della pipeline PDF/OCR, valide solo con use_ocr=true. Le chiavi sono "
            "campi di PDFScrapingRequest (es. extract_md_simple, export_md, converter, "
            "skip_ocr, strategy, include_tables): una chiave sconosciuta viene RIFIUTATA, "
            "non ignorata. Omesso, la pipeline Docling viene comunque usata "
            "(strategy='auto')."
        ),
    )
    id_project: Optional[str] = Field(
        default=None,
        description="Tiledesk project ID — required for analytics routing. "
        "Must be provided by the caller (tiledesk-server passes it "
        "when invoking tiledesk-llm on behalf of a project).",
    )
    request_id: Optional[str] = Field(
        default=None,
        description="Tiledesk conversation/request ID. Links indexing operations to a "
        "specific customer conversation in the analytics platform.",
    )
    situated_context: Optional[SituatedContextConfig] = Field(
        default=None,
        description="Dedicated LLM configuration for Contextual Retrieval (situated context). Allows using a different/cheaper LLM for generating contextual sentences.",
    )
    table_options: Optional[TableOptions] = Field(
        default=None,
        description="Dedicated handling for HTML tables extracted from web pages. When omitted the default TableOptions (adaptive strategy) is applied."
    )
    additional_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Arbitrary key-value pairs merged into every chunk's metadata. "
            "Example: {\"category\": \"tourism\", \"lang\": \"it\"}. "
            "A 'date' value in DD/MM/YYYY format is auto-converted to ISO YYYY-MM-DD. "
            "Keys here override the corresponding base metadata fields."
        ),
    )

    def crawl_options(self) -> Dict[str, Any]:
        """Keyword arguments of web_crawler.crawl_site taken from this request."""
        return {"max_depth": self.max_depth, "max_pages": self.max_pages,
                "ignore_robots": self.ignore_robots, "file_types": self.crawl_file_types}

    @model_validator(mode="after")
    def validate_browser_headers(self):
        if "user-agent" not in self.browser_headers:
            self.browser_headers["user-agent"] = DEFAULT_BROWSER_USER_AGENT
        return self

    @model_validator(mode="after")
    def check_scrape_type(self):
        # Questo import va qui per evitare dipendenze circolari
        from tilellm.models.scraping import ParametersScrapeType4

        if self.scrape_type in (2, 4, 5):
            if self.parameters_scrape_type_4 is None:
                raise ValueError(
                    "parameters_scrape_type_4 must be provided when scrape_type is 2, 4 or 5"
                )
            # Valida il dizionario in ParametersScrapeType4
            if isinstance(self.parameters_scrape_type_4, dict):
                self.parameters_scrape_type_4 = ParametersScrapeType4(
                    **self.parameters_scrape_type_4
                )
        else:
            self.parameters_scrape_type_4 = None
        return self


class MetadataItem(BaseModel):
    id: str
    source: str | None = None
    type: str | None = None
    embedding: Union[str, LlmEmbeddingModel] = Field(
        default_factory=lambda: "text-embedding-ada-002"
    )
    date: str = Field(
        default_factory=lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")
    )
    namespace: Optional[str] = None
    tags: Optional[list[str]] = None


class QuestionAnswer(BaseModel):
    question: str
    namespace: str
    tags: Optional[Union[str, List[str]]] = None
    llm: Optional[str] = Field(default="openai")
    gptkey: Optional[SecretStr] = "sk"
    model: Union[str, LlmEmbeddingModel] = Field(default="gpt-3.5-turbo")
    thinking: Optional[ReasoningConfig] = Field(
        default=None,
        description="Reasoning configuration for advanced models (GPT-5, Claude 4/4.5, Gemini 2.5/3.0, DeepSeek)",
    )
    sparse_encoder: Union[str, "TEIConfig", None] = Field(default="auto")  # Qdrant: the collection decides (bm25 when new); elsewhere splade
    temperature: float = Field(default=0.0)
    top_k: int = Field(default=5)
    max_tokens: int = Field(default=512)
    top_p: Optional[float] = Field(default=1.0)
    stream: Optional[bool] = Field(default_factory=lambda: False)
    embedding: Union[str, LlmEmbeddingModel] = Field(
        default_factory=lambda: "text-embedding-ada-002"
    )
    similarity_threshold: float = Field(default_factory=lambda: 1.0)
    debug: bool = Field(default_factory=lambda: False)
    citations: bool = Field(default_factory=lambda: False)
    alpha: Optional[float] = Field(default=0.5)
    system_context: Optional[str] = None
    search_type: str = Field(default_factory=lambda: "similarity")
    chunks_only: Optional[bool] = Field(default_factory=lambda: False)
    reranking: Union[bool, "TEIConfig", "PineconeRerankerConfig"] = Field(
        default_factory=lambda: False
    )
    reranking_multiplier: int = 3  # moltiplicatore per top_k
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    contextualize_prompt: Optional[bool] = Field(
        default=True,
        description="Enable/disable contextualize_q_system_prompt usage for query rewriting (retrieval)",
    )
    include_history_in_prompt: bool = Field(
        default=True,
        description="Include chat history directly in the LLM prompt for generation context",
    )
    max_history_messages: int = Field(
        default=10,
        description="Maximum number of history messages to include in the prompt",
    )
    conversation_summary: bool = Field(
        default=False, description="Whether to include a summary of the conversation"
    )
    engine: Engine
    chat_history_dict: Optional[Dict[str, "ChatEntry"]] = None
    use_hyde: bool = Field(
        default=False,
        description="Enable HyDE (Hypothetical Document Embeddings) retrieval",
    )
    retrieval_query: Optional[str] = Field(
        default=None,
        description="Override query for retrieval embedding only (used by HyDE and future Self-RAG)",
    )
    use_raptor: bool = Field(
        default=False,
        description="Enable RAPTOR (hierarchical tree-based retrieval) instead of standard RAG",
    )
    use_cache: Union[bool, CacheConfig] = Field(
        default_factory=lambda: CacheConfig(),
        description=(
            "Cache configuration. Accepts either a bool (shortcut: True → all layers on, "
            "False → all off) or an explicit dict like "
            '{"L1": true, "L2": true, "L4": false} to toggle each layer individually. '
            "L1 = exact response cache, L2 = semantic response cache, L4 = embedding cache."
        ),
    )

    @field_validator("use_cache", mode="before")
    @classmethod
    def _normalize_use_cache(cls, v):
        if isinstance(v, bool):
            return CacheConfig(L1=v, L2=v, L4=v)
        if isinstance(v, dict):
            return CacheConfig(**v)
        return v
    id_project: Optional[str] = Field(
        default=None,
        description="Tiledesk project ID (used for analytics).",
    )
    request_id: Optional[str] = Field(
        default=None,
        description="Tiledesk conversation/request ID for analytics.",
    )
    agent_id: Optional[str] = Field(
        default=None,
        description="Tiledesk agent/bot ID for analytics.",
    )
    precomputed_query_embedding: Optional[List[float]] = Field(
        default=None,
        exclude=True,
        description="Internal: dense embedding already computed (e.g. during cache lookup). Skips redundant aembed_query call."
    )

    # @field_validator("temperature")
    # def temperature_range(cls, v):
    #    """Ensures temperature is within valid range (usually 0.0 to 1.0)."""
    #    if not 0.0 <= v <= 1.0:
    #        raise ValueError("Temperature must be between 0.0 and 1.0.")
    #    return v

    @model_validator(mode="after")
    def adjust_temperature_and_validate(self):
        # Ricava il nome del modello come stringa
        model_name: Optional[str] = None
        if isinstance(self.model, str):
            model_name = self.model
        elif isinstance(self.model, LlmEmbeddingModel):
            model_name = self.model.name

        # Se è gpt-5 o superiore, forza temperature a 1.0 e abilita reasoning_effort
        is_gpt_5_plus = False
        if model_name and model_name.startswith("gpt-"):
            try:
                # Estrae il numero dopo "gpt-" (es: gpt-5, gpt-5.1, gpt-6)
                parts = model_name.split("-")
                if len(parts) > 1:
                    version_part = parts[1].split(".")[0]
                    # Rimuove eventuali suffissi non numerici (es: 5mini -> 5)
                    version_digits = "".join(filter(str.isdigit, version_part))
                    if version_digits and int(version_digits) >= 5:
                        is_gpt_5_plus = True
            except (IndexError, ValueError):
                pass

        if is_gpt_5_plus:
            # ponytail: forcing temperature=1.0 was needed on the old chat-completions
            # gpt-5 API (only accepted value). On the current Responses API, reasoning
            # models reject temperature/top_p outright (400) unless reasoning.effort
            # == "none" — and we always default effort to "low"/"medium" below. So the
            # only correct move now is to omit them, not force a value.
            self.temperature = None
            self.top_p = None

            if self.thinking is None:
                self.thinking = ReasoningConfig(
                    reasoning_effort="low",
                    reasoning_summary="auto",
                    show_thinking_stream=False,
                )

            elif self.thinking.reasoning_effort is None:
                self.thinking.reasoning_effort = "low"
                self.thinking.reasoning_summary = "auto"
                self.thinking.show_thinking_stream = False

            return self

        # Se è claude-4 o claude-sonnet-4-*, rimuovi top_p se presente
        if model_name and ("claude-4" in model_name or "claude-sonnet-4" in model_name):
            if self.temperature is not None and self.top_p is not None:
                self.top_p = None

        # Se entrambi sono None, imposta default temperature
        if self.temperature is None and self.top_p is None:
            self.temperature = 0.0

        # Se entrambi sono specificati, gestisci in base al provider
        elif self.temperature is not None and self.top_p is not None:
            # Provider che richiedono temperature (non può essere None)
            if self.llm in ["google"]:
                # Mantieni temperature, rimuovi top_p
                self.top_p = None
            # Provider che richiedono top_p
            elif self.llm in []:  # Aggiungi qui provider che richiedono top_p
                self.temperature = None
            # Provider che accettano entrambi
            elif self.llm in [
                "openai",
                "vllm",
                "groq",
                "deepseek",
                "mistralai",
                "ollama",
            ]:
                # Mantieni entrambi
                pass
            # Anthropic: gestione speciale per claude-4
            elif self.llm in ["anthropic"]:
                # claude-4 non supporta entrambi, mantieni solo temperature
                self.top_p = None
            # Provider che non supportano top_p
            elif self.llm in ["cohere"]:
                self.top_p = None
            else:
                # Default: priorità a temperature
                self.top_p = None

        # Valida i range
        if self.temperature is not None and not 0.0 <= self.temperature <= 1.0:
            raise ValueError("Temperature must be between 0.0 and 1.0.")

        if self.top_p is not None and not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0.0 and 1.0.")

        return self

    @field_validator("top_p")
    def top_p_range(cls, v):
        """Ensures top_p is within valid range (usually 0.0 to 1.0) if provided."""
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError("top_p must be between 0.0 and 1.0.")
        return v

    @field_validator("top_k")
    def top_k_range(cls, v):
        """Ensures top_k is a positive integer."""
        if v <= 0:
            raise ValueError("top_k must be a positive integer.")
        return v

    @model_validator(mode="after")
    def check_citations_max_tokens(self):
        """Sets max_tokens to at least 1024 if citations=True."""
        if self.citations and self.max_tokens < 1024:
            self.max_tokens = 1024
        return self

    @model_validator(mode="after")
    def validate_reranking_consistency(self):
        """
        Assicura che se reranking è True, esista un modello definito.
        """
        if self.reranking is True and not self.reranker_model:
            raise ValueError("reranker_model must be specified if reranking is True")
        return self

    # 2. Campo Calcolato per la configurazione risolta
    @computed_field(
        return_type=Optional[Union[str, "TEIConfig", "PineconeRerankerConfig"]]
    )
    @property
    def reranker_config(
        self,
    ) -> Optional[Union[str, "TEIConfig", "PineconeRerankerConfig"]]:
        """
        Restituisce la configurazione pronta per TileReranker.
        - Se False: None (nessun reranking)
        - Se True: La stringa del modello (reranker_model)
        - Se Config: L'oggetto configurazione stesso
        """
        if self.reranking is False:
            return None

        if self.reranking is True:
            return self.reranker_model

        # Se è già un oggetto TEIConfig o PineconeRerankerConfig
        return self.reranking


class QuestionToLLM(BaseModel):
    question: Union[str, List[MultimodalContent]]
    llm_key: Union[SecretStr, AWSAuthentication]
    llm: str
    model: Union[str, LlmEmbeddingModel] = Field(default="gpt-4o")
    temperature: float = Field(default=0.0)
    max_tokens: int = Field(default=128)
    top_p: Optional[float] = Field(default=1.0)
    stream: Optional[bool] = Field(default_factory=lambda: False)
    stream_tool_events: bool = Field(
        default=False,
        description="With stream=true and tools/servers: also send a 'metadata' event per tool call and "
        "per tool result (status 'tool_call' / 'tool_result': tool name, argument names, outcome, "
        "duration, output size; never argument values or outputs). For audit and tracing.",
    )
    debug: bool = Field(default_factory=lambda: False)
    thinking: Optional[ReasoningConfig] = Field(
        default=None,
        description="Reasoning configuration for advanced models (GPT-5, Claude 4/4.5, Gemini 2.5/3.0, DeepSeek)",
    )
    system_context: str = Field(
        default="You are a helpful AI bot. Always reply in the same language of the question."
    )
    chat_history_dict: Optional[Dict[str, "ChatEntry"]] = None
    n_messages: int = Field(default_factory=lambda: None)
    structured_output: Optional[bool] = Field(default=False)
    output_schema: Optional[Any] = Field(default=None)
    servers: Optional[Dict[str, ServerConfig]] = Field(default_factory=dict)
    tools: Optional[List[str]] = Field(
        default=None, description="List of internal tool names from tool_registry"
    )

    # Modalità di gestione history
    contextualize_prompt: Optional[bool] = Field(
        default=False,
        description="If True, injects the history as text into the system prompt. "
        "If False, passes the history as structured messages (recommended for modern LLMs).",
    )

    # Limitazione history
    max_history_messages: Optional[int] = Field(
        default=None,
        description="Maximum number of turns (question/answer pairs) to keep. None = unlimited. "
        "E.g.: 10 = last 10 turns (20 messages).",
    )

    # Summarization
    summarize_old_history: bool = Field(
        default=False,
        description="If True and max_history_messages is set, automatically summarizes the oldest history "
        "instead of discarding it. Requires an extra LLM call.",
    )
    id_project: Optional[str] = Field(
        default=None,
        description="Tiledesk project ID (used for analytics).",
    )
    request_id: Optional[str] = Field(
        default=None,
        description="Tiledesk conversation/request ID for analytics.",
    )
    agent_id: Optional[str] = Field(
        default=None,
        description="Tiledesk agent/bot ID for analytics.",
    )

    @model_validator(mode="after")
    def adjust_temperature_and_validate(self):
        # Ricava il nome del modello come stringa
        model_name: Optional[str] = None
        if isinstance(self.model, str):
            model_name = self.model
        elif isinstance(self.model, LlmEmbeddingModel):
            model_name = self.model.name

        # Se è gpt-5 o superiore, forza temperature a 1.0 e abilita reasoning_effort
        is_gpt_5_plus = False
        if model_name and model_name.startswith("gpt-"):
            try:
                # Estrae il numero dopo "gpt-" (es: gpt-5, gpt-5.1, gpt-6)
                parts = model_name.split("-")
                if len(parts) > 1:
                    version_part = parts[1].split(".")[0]
                    # Rimuove eventuali suffissi non numerici (es: 5mini -> 5)
                    version_digits = "".join(filter(str.isdigit, version_part))
                    if version_digits and int(version_digits) >= 5:
                        is_gpt_5_plus = True
            except (IndexError, ValueError):
                pass

        if is_gpt_5_plus:
            # ponytail: see twin validator above — gpt-5.x reasoning models reject
            # temperature/top_p outright unless reasoning.effort == "none", which we
            # never default to, so omit rather than force temperature=1.0.
            self.temperature = None
            self.top_p = None

            if self.thinking is None:
                self.thinking = ReasoningConfig(reasoning_effort="medium")
            elif self.thinking.reasoning_effort is None:
                self.thinking.reasoning_effort = "medium"

            return self

        # Se è claude-4 o claude-sonnet-4-*, rimuovi top_p se presente
        if model_name and ("claude-4" in model_name or "claude-sonnet-4" in model_name):
            if self.temperature is not None and self.top_p is not None:
                self.top_p = None

        # Se entrambi sono None, imposta default temperature
        if self.temperature is None and self.top_p is None:
            self.temperature = 0.0

        # Se entrambi sono specificati, gestisci in base al provider
        elif self.temperature is not None and self.top_p is not None:
            # Provider che richiedono temperature (non può essere None)
            if self.llm in ["google"]:
                # Mantieni temperature, rimuovi top_p
                self.top_p = None
            # Provider che richiedono top_p
            elif self.llm in []:  # Aggiungi qui provider che richiedono top_p
                self.temperature = None
            # Provider che accettano entrambi
            elif self.llm in [
                "openai",
                "vllm",
                "groq",
                "deepseek",
                "mistralai",
                "ollama",
            ]:
                # Mantieni entrambi
                pass
            # Anthropic: gestione speciale per claude-4
            elif self.llm in ["anthropic"]:
                # claude-4 non supporta entrambi, mantieni solo temperature
                self.top_p = None
            # Provider che non supportano top_p
            elif self.llm in ["cohere"]:
                self.top_p = None
            else:
                # Default: priorità a temperature
                self.top_p = None

        # Valida i range
        if self.temperature is not None and not 0.0 <= self.temperature <= 1.0:
            raise ValueError("Temperature must be between 0.0 and 1.0.")

        if self.top_p is not None and not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0.0 and 1.0.")

        return self

    @field_validator("n_messages")
    def n_messages_range(cls, v):
        """Ensures n_messages is within greater than 0"""
        if v is not None and not v > 0:  # Aggiungi la verifica per None
            raise ValueError("n_messages must be greater than 0")
        return v

    @field_validator("max_tokens")
    def max_tokens_range(cls, v):
        """Ensures max_tokens is a positive integer."""

        if not 50 <= v <= 132000:
            raise ValueError("max_tokens must be between 50 and 132000.")
        return v

    @field_validator("top_p")
    def top_p_range(cls, v):
        """Ensures top_p is within valid range (usually 0.0 to 1.0) if provided."""
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError("top_p must be between 0.0 and 1.0.")
        return v

    def create_mcp_client(self):
        """Crea un'istanza di MultiServerMCPClient dalla configurazione"""
        import logging
        _log = logging.getLogger(__name__)
        from tilellm.shared.mcp_tool_calls import (
            FixedToolArguments, mcp_httpx_client_factory, tool_errors_to_result,
        )
        config_dict = {
            name: server_config.model_dump(
                exclude_unset=True, exclude={"enabled_tools", "parameters"}
            )
            for name, server_config in self.servers.items()
        }
        for cfg in config_dict.values():
            if cfg.get("transport") in ("sse", "streamable_http", "http", "streamable-http"):
                cfg["httpx_client_factory"] = mcp_httpx_client_factory
        # errors outermost: also catches a failure inside the arguments interceptor
        client = MultiServerMCPClient(
            config_dict,
            tool_interceptors=[tool_errors_to_result, FixedToolArguments()],
        )
        for name, cfg in config_dict.items():
            headers = cfg.get("headers") or {}
            _log.info(
                "MCP server %r create_mcp_client: transport=%s url=%r headers=%d chiavi %s",
                name,
                cfg.get("transport"),
                _redact_url(cfg.get("url")),
                len(headers),
                list(headers.keys()) if headers else None,
            )
        return client

    def get_question_content(self) -> Union[str, List[Dict[str, Any]]]:
        """
        Prepare the question content in the correct format for LangChain.
            - If the question is a string, it returns it.
            - If it is a multimodal list, it formats it as required.
        """
        if isinstance(self.question, str):
            # Caso semplice: solo testo
            return self.question

        if isinstance(self.question, list):
            # Caso multimodale: costruisce la lista di dizionari
            formatted_content = []
            for item in self.question:
                # Grazie al polimorfismo, ogni oggetto (TextContent, ImageContent)
                # sa come formattarsi correttamente.
                formatted_content.append(item.to_langchain_format())
            return formatted_content

        # Fallback nel caso di un tipo non previsto
        raise TypeError("The 'question' type is not supported.")


class ToolOptions(RootModel[Dict[str, Any]]):
    pass


# Risolvi forward references dopo che ChatEntry è caricato
def rebuild_llm_models():
    from tilellm.models.chat import ChatEntry

    QuestionAnswer.model_rebuild()
    QuestionToLLM.model_rebuild()
