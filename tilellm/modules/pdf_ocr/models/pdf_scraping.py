"""
Models for PDF scraping functionality using Dolphin.
"""

from enum import Enum
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, SecretStr

from tilellm.models import LlmEmbeddingModel
from tilellm.models.llm import ItemSingle


class PDFScrapingRequest(ItemSingle):
    """
    Model for PDF scraping request. Inherits from ItemSingle for RAG integration.
    """
    llm: Optional[str] = Field(default="openai")
    gptkey: Optional[SecretStr] = "sk"
    model: Union[str, LlmEmbeddingModel] = Field(default="gpt-3.5-turbo")
    temperature: float = Field(default=0.7)
    top_k: int = Field(default=5)
    max_tokens: int = Field(default=512)
    top_p: Optional[float] = Field(default=1.0)
    debug: bool = Field(default_factory=lambda: False)
    file_name: str = Field(..., description="Original file name with extension (e.g., 'document.pdf').")
    file_content: str = Field(..., description="File content encoded as Base64 or URL (http/https).")
    include_images: bool = Field(True, description="Whether to include image descriptions.")
    include_tables: bool = Field(True, description="Whether to include table extraction.")
    include_text: bool = Field(True, description="Whether to include text extraction.")
    include_formulas: bool = Field(True, description="Whether to include formula extraction.")
    index_tables_to_vector_store: bool = Field(True, description="Whether to index table descriptions to vector store.")
    index_images_to_vector_store: bool = Field(True, description="Whether to index image captions to vector store.")
    max_batch_size: Optional[int] = Field(16, description="Maximum batch size for processing elements.")
    webhook_url: Optional[str] = Field(None, description="URL to notify when processing is complete.")
    callback_token: Optional[str] = Field(None, description="Token for webhook authentication.")
    unstructured_config: Optional[Dict[str, Any]] = Field(None, description="Unstructured configuration overrides.")
    use_docling: bool = Field(False, description="Use new Docling-based advanced pipeline.")
    strategy: Optional[str] = Field(None, description="Processing strategy: 'auto' or 'fast' (new Docling pipeline, requires URL), 'quality' (legacy MinIO pipeline).")
    extract_entities: bool = Field(False, description="Whether to extract semantic entities using GraphRAG.")
    extract_structure: bool = Field(True, description="Whether to extract hierarchical document structure.")
    extract_md_simple: bool = Field(False, description="If True, extracts a single Markdown document from the entire PDF with enhanced image/table descriptions, then indexes it with MD-specific chunking.")
    export_md: bool = Field(False, description="If True (only with extract_md_simple), uploads the assembled Markdown to MinIO and returns its path in the result as 'markdown_path'.")
    converter: str = Field("docling", description="PDF converter engine for extract_md_simple (registry name). Default 'docling'; other engines: lighton, remote (external PDF->markdown service).")
    skip_ocr: bool = Field(False, description="Converter hint for extract_md_simple: skip OCR. Use on native-digital PDFs (faster and more accurate than OCR-ing a clean text layer).")
    converter_options: Optional[Dict[str, Any]] = Field(None, description="Per-request config passed to the selected converter (e.g. LightOnOCR endpoint_url/api_key/model). Merged into the converter's options. For docling: ocr_engine ('auto'|'rapidocr'|'tesseract'), ocr_lang (e.g. ['ita']), force_full_page_ocr (bool) — choose the OCR for scans the default engine misreads.")
    doc_date: Optional[str] = Field(None, description="Document adoption/emission date in ISO format (YYYY-MM-DD). Written as 'date' in chunk metadata and used by the temporal digest filter.")
    additional_metadata: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Arbitrary key-value pairs merged into every chunk's metadata. "
            "Example: {\"date\": \"14/05/2026\", \"ente\": \"ASL Brindisi\"}. "
            "A 'date' value in DD/MM/YYYY format is auto-converted to ISO YYYY-MM-DD. "
            "Keys here override the corresponding base metadata fields."
        ),
    )
    force_reprocess: bool = Field(
        False,
        description=(
            "If True, bypass the idempotency guard and reprocess the document even if it "
            "was already successfully indexed. Use this to re-ingest after content corrections."
        ),
    )

    def is_url(self) -> bool:
        """Check if file_content is a URL."""
        return self.file_content.startswith(('http://', 'https://'))


class PDFElementType(str, Enum):
    """
    Enum for PDF element types.
    """
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    FORMULA = "formula"
    CODE = "code"
    HEADING = "heading"
    LIST = "list"


class PDFElement(BaseModel):
    """
    Model for a single PDF element.
    """
    element_type: PDFElementType = Field(..., description="Type of the element.")
    content: str = Field(..., description="Extracted content of the element.")
    page_number: int = Field(..., description="Page number where the element was found.")
    reading_order: int = Field(..., description="Reading order on the page.")
    bbox: Optional[List[float]] = Field(None, description="Bounding box coordinates [x1, y1, x2, y2].")
    confidence: Optional[float] = Field(None, description="Confidence score for the extraction.")


class PDFPage(BaseModel):
    """
    Model for a single PDF page.
    """
    page_number: int = Field(..., description="Page number.")
    elements: List[PDFElement] = Field(..., description="Elements extracted from this page.")
    markdown_content: str = Field(..., description="Markdown representation of the page content.")


class PDFScrapingResponse(BaseModel):
    """
    Model for PDF scraping response (full result, typically delivered via webhook).
    """
    file_name: str = Field(..., description="Original file name.")
    total_pages: int = Field(..., description="Total number of pages processed.")
    pages: List[PDFPage] = Field(default_factory=list, description="List of processed pages.")
    markdown_content: Optional[str] = Field(None, description="Complete markdown representation of the document.")
    processing_time: Optional[float] = Field(None, description="Total processing time in seconds.")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata about the processing.")


class PDFScrapingStatus(str, Enum):
    """
    Enum for PDF scraping status.
    """
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class PDFScrapingJob(BaseModel):
    """
    Model for PDF scraping job tracking.
    """
    job_id: str = Field(..., description="Unique job identifier.")
    file_name: str = Field(..., description="Original file name.")
    status: PDFScrapingStatus = Field(..., description="Current job status.")
    created_at: float = Field(..., description="Job creation timestamp.")
    started_at: Optional[float] = Field(None, description="Job start timestamp.")
    completed_at: Optional[float] = Field(None, description="Job completion timestamp.")
    error_message: Optional[str] = Field(None, description="Error message if job failed.")
    result: Optional[Dict[str, Any]] = Field(None, description="Lightweight processing summary if completed.")


class PDFScrapingAcceptResponse(BaseModel):
    """
    Model for PDF scraping acceptance response.
    """
    job_id: str = Field(..., description="Unique job identifier.")
    status: str = Field("accepted", description="Job acceptance status.")
    message: str = Field(..., description="Acceptance message.")
    estimated_time: Optional[int] = Field(None, description="Estimated processing time in seconds.")
    already_processed: Optional[bool] = Field(
        None,
        description="True when the document was already successfully indexed and no new task was dispatched.",
    )
    already_queued: Optional[bool] = Field(
        None,
        description="True when the document is currently queued or being processed by a worker.",
    )


class PDFScrapingStatusResponse(BaseModel):
    """
    Model for PDF scraping status response.
    The full document result (pages, markdown) is delivered via webhook.
    This response contains only lightweight summary data.
    """
    job_id: str = Field(..., description="Unique job identifier.")
    status: PDFScrapingStatus = Field(..., description="Current job status.")
    progress: Optional[float] = Field(None, description="Processing progress (0-100).")
    message: Optional[str] = Field(None, description="Status message.")
    result: Optional[Dict[str, Any]] = Field(None, description="Lightweight processing summary (num_chunks, num_images, etc.).")
    error_message: Optional[str] = Field(None, description="Error message if failed.")