"""
ComplianceChecker v2 — data models.

Estende il modulo v1 con:
- Criteri discrezionali (modalità variabile / proporzionale / on_off)
- Scoring: coefficiente 0–1 × max_points (L. 36/2023)
- human_review_required con reason esplicita
- YAML come formato di input per i requisiti di gara
- Estrazione xlsx → YAML (LLM-assisted)

I modelli v1 (models.py, logic.py) NON vengono modificati.
"""
import io
from enum import StrEnum
from typing import Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, SecretStr, computed_field, field_validator, model_validator

from tilellm.models import Engine, LlmEmbeddingModel
from tilellm.models.llm import PineconeRerankerConfig, TEIConfig
from tilellm.modules.compliance_checker.models import (
    COMPLIANCE_RERANKER_MODEL,
    COMPLIANCE_RERANKING_MULTIPLIER,
    SEARCH_QUERY_DESCRIPTION,
    ComplianceResult,
    _DEFAULT_JUDGMENT_MAP,
)


# ---------------------------------------------------------------------------
# 1.1 — DiscretionaryMode
# ---------------------------------------------------------------------------

class DiscretionaryMode(StrEnum):
    VARIABILE = "variabile"
    PROPORZIONALE = "proporzionale"
    ON_OFF = "on_off"


class DiscretionaryDirection(StrEnum):
    """Verso del criterio `proporzionale`: quale estremo vince il punteggio pieno.

    Es. "maggiore ampiezza gamma" è DIRETTO (il valore più alto vince), "minor
    temperatura di polimerizzazione" o "tempo di miscelazione minore" sono INVERSO
    (il valore più basso vince). Va dichiarato dall'utente in tabella — non viene
    mai inferito automaticamente dal testo del criterio (solo segnalato, vedi
    `xlsx_taxonomy.resolve_direction`)."""
    DIRETTO = "diretto"
    INVERSO = "inverso"


# ---------------------------------------------------------------------------
# 1.2 — TabularRequirementV2
# ---------------------------------------------------------------------------

class TabularRequirementV2(BaseModel):
    """Requisito tabellare (presenza/assenza) — allineato a RequirementItem v1."""
    id: str
    text: str
    mandatory: bool = True
    search_query: Optional[str] = Field(default=None, description=SEARCH_QUERY_DESCRIPTION)


# ---------------------------------------------------------------------------
# 1.3 — DiscretionaryCriterion
# ---------------------------------------------------------------------------

class DiscretionaryCriterion(BaseModel):
    """Criterio discrezionale con punteggio massimo e modalità di attribuzione."""
    id: str
    text: str
    search_query: Optional[str] = Field(default=None, description=SEARCH_QUERY_DESCRIPTION)
    mode: DiscretionaryMode
    max_points: float
    human_only: bool = Field(
        default=False,
        description="Se True il criterio non viene mai valutato dall'IA (es. criteri soggettivi).",
    )
    notes: Optional[str] = None
    direction: DiscretionaryDirection = Field(
        default=DiscretionaryDirection.DIRETTO,
        description=(
            "Solo per mode=proporzionale: 'diretto' se il valore misurato più alto vince "
            "il punteggio pieno (es. ampiezza gamma), 'inverso' se vince il più basso "
            "(es. minor temperatura, minor tempo di miscelazione). Va dichiarato "
            "esplicitamente in tabella dall'utente."
        ),
    )
    quantity_from_l01: bool = Field(
        default=False,
        description=(
            "Se True la grandezza confrontabile del criterio (measured_quantity) è il "
            "NUMERO DI PRODOTTI elencati nell'L01 dell'operatore, non un valore estratto "
            "dai documenti. Serve per l'ampiezza di gamma: il listino sta nell'L01, che "
            "non viene indicizzato, quindi il giudice LLM non potrebbe mai misurarlo. "
            "Richiede un 'l01_xlsx_url'; la misura del giudice, se presente, ha la precedenza."
        ),
    )
    baseline: Optional[float] = Field(
        default=None,
        description=(
            "Solo per mode=proporzionale: valore a cui corrispondono ZERO punti (es. 70 per "
            "'se uguale a 70 = 0, se > 70 proporzionale'). Con la soglia il punteggio è "
            "proporzionale alla distanza dalla soglia: (q − soglia)/(migliore − soglia) × max "
            "(verso diretto; speculare per l'inverso); chi non la supera prende 0. Va dichiarata "
            "esplicitamente in tabella: non viene mai dedotta dal testo del criterio."
        ),
    )
    unit: Optional[str] = Field(
        default=None,
        description=(
            "Solo per mode=proporzionale: unità di misura in cui confrontare le quantità "
            "(es. 'min', 'MPa', '°C'). Il giudice deve esprimere la quantità in questa unità; "
            "una quantità dichiarata in un'altra unità non riceve punteggio."
        ),
    )

    @field_validator("max_points")
    @classmethod
    def _max_points_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"max_points deve essere > 0, ricevuto {v}")
        return v


# ---------------------------------------------------------------------------
# 1.4 — TenderInfo
# ---------------------------------------------------------------------------

class TenderInfo(BaseModel):
    """Metadati del lotto/gara — radice del documento YAML."""
    title: str
    lot_id: str
    lot_name: str
    source_file: Optional[str] = None


# ---------------------------------------------------------------------------
# 1.5 — TenderLotRequirements (radice del documento YAML)
# ---------------------------------------------------------------------------

class _RequirementsBlock(BaseModel):
    tabular: List[TabularRequirementV2] = Field(default_factory=list)
    discretionary: List[DiscretionaryCriterion] = Field(default_factory=list)


class TenderLotRequirements(BaseModel):
    """
    Documento YAML che rappresenta i requisiti di un singolo lotto di gara.

    Usato sia come output dell'endpoint xlsx→YAML (dopo revisione umana)
    sia come input del check v2.
    """
    tender: TenderInfo
    requirements: _RequirementsBlock = Field(default_factory=_RequirementsBlock)

    @model_validator(mode="after")
    def _no_duplicate_ids(self) -> "TenderLotRequirements":
        tab_ids = [r.id for r in self.requirements.tabular]
        disc_ids = [c.id for c in self.requirements.discretionary]
        for id_list, label in [(tab_ids, "tabular"), (disc_ids, "discretionary")]:
            seen = set()
            for rid in id_list:
                if rid in seen:
                    raise ValueError(
                        f"ID duplicato nei requisiti {label}: '{rid}'. "
                        "Ogni requisito deve avere un id univoco."
                    )
                seen.add(rid)
        return self

    @classmethod
    def from_yaml(cls, yaml_text: str) -> "TenderLotRequirements":
        """
        Costruisce l'istanza da una stringa YAML.

        Raises:
            ValueError: YAML malformato o schema non valido.
        """
        try:
            data = yaml.safe_load(yaml_text)
        except yaml.YAMLError as e:
            raise ValueError(f"YAML malformato: {e}") from e
        if not isinstance(data, dict):
            raise ValueError("YAML non valido: il documento deve essere un mapping.")
        try:
            return cls.model_validate(data)
        except Exception as e:
            raise ValueError(f"Schema YAML non valido: {e}") from e

    def to_yaml(self) -> str:
        """Serializza in stringa YAML UTF-8, pronta per revisione umana."""
        # mode="json" converte StrEnum → str, evitando tag !!python/object nel YAML
        data = self.model_dump(mode="json", exclude_none=True)
        return yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# 1.6 — ExtractRequirementsRequest
# ---------------------------------------------------------------------------

class ExtractRequirementsRequest(BaseModel):
    """Richiesta di estrazione YAML da file xlsx."""
    source: str = Field(..., description="URL del file xlsx contenente i criteri di gara.")
    output_format: str = Field(
        default="yaml",
        description="Formato di output: 'yaml' (default, JSON con i documenti YAML) "
                    "oppure 'xlsx' (workbook standardizzato scaricabile per la revisione business).",
    )
    llm: Optional[str] = Field(default="openai")
    gptkey: Optional[SecretStr] = Field(default=None)
    model: Union[str, LlmEmbeddingModel] = Field(default="gpt-4o-mini")
    embedding: Union[str, LlmEmbeddingModel] = Field(default="text-embedding-3-small")
    temperature: float = Field(default=0.0)
    top_p: Optional[float] = Field(default=1.0)
    max_tokens: int = Field(default=2048)
    debug: bool = Field(default=False)
    id_project: Optional[str] = Field(default=None, description="Tiledesk project ID per analytics token.")
    request_id: Optional[str] = Field(default=None, description="ID richiesta Tiledesk per analytics.")

    @field_validator("output_format", mode="before")
    @classmethod
    def _normalize_extract_format(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("output_format deve essere una stringa.")
        v = v.strip().lower()
        if v not in {"yaml", "xlsx"}:
            raise ValueError(f"output_format '{v}' non valido. Ammessi: ['xlsx', 'yaml'].")
        return v


# ---------------------------------------------------------------------------
# 1.7 — ExtractRequirementsResponse / LotYamlDocument
# ---------------------------------------------------------------------------

class LotYamlDocument(BaseModel):
    """YAML dei requisiti per un singolo lotto, pronto per revisione umana."""
    lot_id: str
    lot_name: str
    yaml: str = Field(..., description="Contenuto YAML del documento TenderLotRequirements.")
    warnings: List[str] = Field(
        default_factory=list,
        description="Avvisi emessi durante l'estrazione (es. criteri marcati human_only).",
    )


class ExtractRequirementsResponse(BaseModel):
    """Risposta dell'endpoint /requirements/extract — un documento YAML per lotto."""
    lots: List[LotYamlDocument]
    token_usage: Optional[Dict] = Field(
        default=None,
        description="Consumo token dell'estrazione LLM. Popolato solo quando debug=true.",
    )


# ---------------------------------------------------------------------------
# 1.7b — RequirementsToXlsxRequest (YAML requisiti → xlsx revisionabile)
# ---------------------------------------------------------------------------

class RequirementsToXlsxRequest(BaseModel):
    """
    Richiesta di export di un documento YAML di requisiti come workbook xlsx
    standardizzato, pronto per la revisione dell'operatore business.

    Trasformazione **deterministica (nessun LLM)**: i requisiti vengono forniti
    come YAML inline oppure via URL (mutuamente esclusivi).
    """
    requirements_yaml: Optional[str] = Field(
        default=None,
        description="Contenuto YAML del documento TenderLotRequirements passato inline.",
    )
    requirements_yaml_url: Optional[str] = Field(
        default=None,
        description="URL di un documento YAML TenderLotRequirements da scaricare.",
    )

    @model_validator(mode="after")
    def _validate_source(self) -> "RequirementsToXlsxRequest":
        has_inline = bool(self.requirements_yaml and self.requirements_yaml.strip())
        has_url = bool(self.requirements_yaml_url and self.requirements_yaml_url.strip())
        if has_inline and has_url:
            raise ValueError(
                "'requirements_yaml' e 'requirements_yaml_url' sono mutuamente esclusivi: "
                "fornire uno solo dei due."
            )
        if not has_inline and not has_url:
            raise ValueError(
                "Fornire 'requirements_yaml' (YAML inline) oppure "
                "'requirements_yaml_url' (URL al documento YAML)."
            )
        return self


# ---------------------------------------------------------------------------
# 1.8 — ComplianceRequestV2
# ---------------------------------------------------------------------------

class ComplianceRequestV2(BaseModel):
    """
    Richiesta di check v2: tabellari + discrezionali.

    I requisiti vengono forniti come YAML (inline oppure via URL, mutuamente esclusivi).
    """
    # Requisiti: esattamente uno dei due deve essere fornito
    requirements_yaml: Optional[str] = Field(
        default=None,
        description="Contenuto YAML del documento TenderLotRequirements passato inline nel body.",
    )
    requirements_yaml_url: Optional[str] = Field(
        default=None,
        description="URL di un documento YAML TenderLotRequirements da scaricare.",
    )
    requirements_xlsx_url: Optional[str] = Field(
        default=None,
        description="URL di un workbook xlsx standardizzato (prodotto da "
                    "/requirements/extract con output_format=xlsx) revisionato dall'utente business.",
    )
    requirements_lot_id: Optional[str] = Field(
        default=None,
        description="lot_id del lotto da valutare quando il file xlsx contiene più lotti. "
                    "Ignorato per gli input YAML (sempre mono-lotto).",
    )

    # Controllo di coerenza L01 → PDF (opzionale, opt-in): URL del file prodotti L01.
    # Se valorizzato, per ogni prodotto in L01 si verifica la presenza di una scheda PDF.
    l01_xlsx_url: Optional[str] = Field(
        default=None,
        description="URL del workbook xlsx L01 (elenco prodotti dell'OE). Se fornito, "
                    "attiva il controllo di coerenza L01→PDF nel report (l01_check).",
    )

    # Soglia confidence sotto la quale si attiva human_review_required
    min_confidence: float = Field(
        default=0.6,
        description="Soglia minima di confidenza: sotto questa soglia il risultato viene flaggato per revisione umana.",
    )

    exclude_chiarimenti: bool = Field(
        default=True,
        description=(
            "Se True (default), esclude dal retrieval di TUTTI i requisiti (Conformità, "
            "Tabellare, Discrezionale) i chunk con metadata.doc_type='chiarimento' — le risposte "
            "ai chiarimenti di gara non possono integrare la documentazione di offerta, solo "
            "rimandare a pagine esistenti. Richiede che il chunk sia stato taggato in ingestion "
            "(additional_metadata={'doc_type': 'chiarimento'}); non ha effetto sui chunk non taggati."
        ),
    )

    capitolato_namespace: Optional[str] = Field(
        default=None,
        description=(
            "Namespace CONDIVISO (uno per lotto/gara, non per operatore) con capitolato "
            "tecnico/disciplinare ufficiali. Se fornito, per ogni criterio discrezionale/"
            "tabellare viene recuperata evidenza anche da qui — oltre a quella dell'offerta — "
            "così il giudice può segnalare difformità tra richiesto e offerto in "
            "'capitolato_discrepancy'. La tabella criteri resta l'unica fonte di punteggio: "
            "il capitolato è un vincolo di verifica aggiuntivo, mai un sostituto. Se assente, "
            "comportamento identico a prima (nessuna retrieval né prompt aggiuntivi). NON si "
            "applica al path Conformità (giudice v1, senza sezione capitolato nel prompt)."
        ),
    )

    # Vector store / retrieval
    namespace: str
    engine: Engine
    embedding: Union[str, LlmEmbeddingModel] = Field(default="text-embedding-3-small")
    sparse_encoder: Union[str, TEIConfig, None] = Field(default="auto")  # Qdrant: the collection decides (bm25 when new); elsewhere splade
    top_k: int = Field(default=8)
    search_type: str = Field(default="similarity")

    # LLM (judge)
    llm: Optional[str] = Field(default="openai")
    gptkey: Optional[SecretStr] = Field(default=None)
    model: Union[str, LlmEmbeddingModel] = Field(default="gpt-4o-mini")
    temperature: float = Field(default=0.0)
    top_p: Optional[float] = Field(default=1.0)
    max_tokens: int = Field(default=512)
    debug: bool = Field(
        default=False,
        description="Se true, include il blocco 'token_usage' (per-chiamata + aggregato) nella risposta.",
    )

    # Analytics routing (come nelle altre API)
    id_project: Optional[str] = Field(
        default=None,
        description="Tiledesk project ID per il routing analytics del consumo token.",
    )
    request_id: Optional[str] = Field(
        default=None,
        description="ID conversazione/richiesta Tiledesk, propagato negli eventi analytics.",
    )

    # Reranking
    reranking: Union[bool, TEIConfig, PineconeRerankerConfig] = Field(default=False)
    reranking_multiplier: int = Field(default=COMPLIANCE_RERANKING_MULTIPLIER)
    reranker_model: str = Field(default=COMPLIANCE_RERANKER_MODEL)

    # Concorrenza
    max_concurrent_requirements: int = Field(default=3)

    @computed_field(return_type=Optional[Union[str, TEIConfig, PineconeRerankerConfig]])
    @property
    def reranker_config(self) -> Optional[Union[str, TEIConfig, PineconeRerankerConfig]]:
        """Resolved reranker config passed to TileReranker; None when reranking is disabled."""
        if self.reranking is False:
            return None
        if self.reranking is True:
            return self.reranker_model
        return self.reranking

    @model_validator(mode="after")
    def _validate_requirements_source(self) -> "ComplianceRequestV2":
        has_inline = bool(self.requirements_yaml and self.requirements_yaml.strip())
        has_url = bool(self.requirements_yaml_url and self.requirements_yaml_url.strip())
        has_xlsx = bool(self.requirements_xlsx_url and self.requirements_xlsx_url.strip())
        provided = sum([has_inline, has_url, has_xlsx])
        if provided > 1:
            raise ValueError(
                "'requirements_yaml', 'requirements_yaml_url' e 'requirements_xlsx_url' "
                "sono mutuamente esclusivi: fornire una sola sorgente dei requisiti."
            )
        if provided == 0:
            raise ValueError(
                "Fornire 'requirements_yaml' (YAML inline), 'requirements_yaml_url' "
                "(URL YAML) oppure 'requirements_xlsx_url' (URL workbook xlsx standardizzato)."
            )
        return self


# ---------------------------------------------------------------------------
# 1.8b — L01 products-consistency check (L01 -> PDF)
# ---------------------------------------------------------------------------

class L01Product(BaseModel):
    """Prodotto letto dal file strutturato L01 (elenco prodotti offerti dall'OE)."""
    code: Optional[str] = None
    name: str = ""


class L01ReconItem(BaseModel):
    """Esito della verifica di un singolo prodotto L01 contro le schede PDF."""
    code: Optional[str] = None
    name: str = ""
    present_in_pdf: bool = False
    matched_by: Optional[str] = Field(
        default=None,
        description="Come è stato trovato nel PDF: 'code' (match sul codice) o 'name' (fallback nome). None se assente.",
    )
    evidence_document: str = ""
    evidence_text: str = ""


class L01CheckResult(BaseModel):
    """
    Controllo di coerenza L01 → PDF: per ogni prodotto dichiarato in L01 verifica
    che esista una scheda PDF (nel namespace) che lo supporta.

    `used` dichiara esplicitamente se il controllo è stato eseguito (l01_xlsx_url fornito).
    """
    used: bool = False
    l01_products_total: int = 0
    matched: int = 0
    missing_count: int = 0
    missing: List[str] = Field(
        default_factory=list,
        description="Codici (o nomi se il codice manca) dei prodotti L01 non riscontrati nei PDF.",
    )
    items: List[L01ReconItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 1.9 — DiscretionaryResult
# ---------------------------------------------------------------------------

class DiscretionaryResult(BaseModel):
    """Risultato della valutazione di un singolo criterio discrezionale."""
    criterion_id: str
    criterion_text: str
    mode: DiscretionaryMode
    max_points: float

    # Scoring (None per proporzionale e human_only)
    coefficient: Optional[float] = None
    score: Optional[float] = None

    # Solo per mode=proporzionale
    measured_value: Optional[str] = Field(
        default=None,
        description="Valore misurabile estratto dall'offerta (es. '14 misure 4.0–10.5 mm').",
    )
    measured_quantity: Optional[float] = Field(
        default=None,
        description="Grandezza numerica confrontabile per il proporzionale (normalizzazione cross-operatore).",
    )
    direction: DiscretionaryDirection = Field(
        default=DiscretionaryDirection.DIRETTO,
        description="Copiato dal criterio (`DiscretionaryCriterion.direction`): verso usato da resolve_proportional.",
    )
    baseline: Optional[float] = Field(
        default=None, description="Copiato dal criterio: soglia a zero punti usata da resolve_proportional.",
    )
    unit: Optional[str] = Field(
        default=None, description="Copiato dal criterio: unità di confronto dichiarata.",
    )
    measured_unit: Optional[str] = Field(
        default=None, description="Unità in cui il giudice ha espresso measured_quantity.",
    )
    proportional_auto: bool = Field(
        default=False,
        description=(
            "True quando lo score proporzionale è stato calcolato automaticamente sul confronto "
            "tra operatori (valutazione massiva): è una proposta che resta da confermare."
        ),
    )
    hyde_used: bool = Field(
        default=False,
        description=(
            "True quando il risultato è stato ottenuto tramite il fallback HyDE "
            "(riformulazione della query di ricerca dopo un primo recupero senza "
            "evidenza sufficiente) invece che al primo tentativo di retrieval. "
            "Prima di questo campo era deducibile solo leggendo 'motivation'."
        ),
    )

    motivation: str
    confidence: float

    capitolato_discrepancy: Optional[str] = Field(
        default=None,
        description=(
            "Difformità rilevata dal giudice tra il vincolo del capitolato (quando "
            "ComplianceRequestV2.capitolato_namespace è fornito) e quanto offerto. "
            "Null se non è stato fornito un capitolato o se nessuna difformità è emersa."
        ),
    )

    human_review_required: bool = False
    human_review_reason: Optional[str] = Field(
        default=None,
        description="Motivo esplicito per cui è richiesta la revisione umana.",
    )

    # Audit: il modello ha prodotto un giudizio ma NON è stato possibile ancorare
    # la citazione a uno specifico chunk (evidence_text/source_chunk_index assenti).
    # Il punteggio resta valido, ma il riferimento documentale è un fallback non
    # verificato: l'operatore umano dovrebbe controllarlo manualmente.
    citation_attributed: bool = Field(
        default=True,
        description=(
            "False quando il giudizio è stato prodotto su evidenze disponibili ma il "
            "modello non ha fornito una citazione ancorabile (riferimento documentale "
            "non affidabile, da verificare manualmente)."
        ),
    )

    # Audit trail (allineato a ComplianceResult v1)
    evidence_document: str = ""
    evidence_page: int = 1
    evidence_section: str = ""
    evidence_text: str = ""
    evidence_chunk_index: int = 0
    evidence_chunk_ids: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 1.10 — ComplianceSummaryV2
# ---------------------------------------------------------------------------

class TabularSummary(BaseModel):
    """Contatori per i requisiti tabellari (semantica v1)."""
    total: int = 0
    compliant: int = 0
    non_compliant: int = 0
    partial: int = 0
    not_verifiable: int = 0
    compliance_rate: float = 0.0

    @model_validator(mode="after")
    def _compute_rate(self) -> "TabularSummary":
        verifiable = self.total - self.not_verifiable
        if verifiable > 0 and self.compliance_rate == 0.0 and self.compliant > 0:
            self.compliance_rate = round(self.compliant / verifiable, 4)
        return self


class ComplianceSummaryV2(BaseModel):
    """Riepilogo completo: requisiti tabellari + criteri discrezionali."""
    tabular: TabularSummary = Field(default_factory=TabularSummary)

    discretionary_total: int = 0
    ai_scored_count: int = Field(
        default=0,
        description="Criteri discrezionali effettivamente valutati dall'IA (con score non None).",
    )
    ai_scored_points: float = Field(
        default=0.0,
        description="Somma dei punteggi assegnati dall'IA.",
    )
    ai_max_scorable_points: float = Field(
        default=0.0,
        description="Punteggio massimo ottenibile dai criteri valutati dall'IA.",
    )
    human_review_count: int = Field(
        default=0,
        description="Criteri che richiedono revisione umana.",
    )
    human_review_points: float = Field(
        default=0.0,
        description="Punteggio massimo in attesa di revisione umana.",
    )
    citation_unattributed_count: int = Field(
        default=0,
        description=(
            "Criteri valutati dall'IA per i quali la citazione documentale non è stata "
            "attribuibile a un chunk: riferimento da verificare manualmente (audit)."
        ),
    )

    @classmethod
    def from_results(
        cls,
        tabular_results: List[ComplianceResult],
        disc_results: List[DiscretionaryResult],
    ) -> "ComplianceSummaryV2":
        # Tabular counters
        counts: Dict[str, int] = {
            "compliant": 0, "non_compliant": 0, "partial": 0, "not_verifiable": 0,
        }
        for r in tabular_results:
            key = r.judgment if r.judgment in counts else "not_verifiable"
            counts[key] += 1
        total_tab = len(tabular_results)
        verifiable = total_tab - counts["not_verifiable"]
        rate = round(counts["compliant"] / verifiable, 4) if verifiable > 0 else 0.0
        tab_summary = TabularSummary(
            total=total_tab,
            compliance_rate=rate,
            **counts,
        )

        # Discretionary counters
        ai_count = 0
        ai_pts = 0.0
        ai_max = 0.0
        hr_count = 0
        hr_pts = 0.0
        citation_unattributed = 0
        for d in disc_results:
            if not d.citation_attributed:
                citation_unattributed += 1
            if d.human_review_required:
                hr_count += 1
                hr_pts += d.max_points
            elif d.score is not None:
                ai_count += 1
                ai_pts += d.score
                ai_max += d.max_points

        return cls(
            tabular=tab_summary,
            discretionary_total=len(disc_results),
            ai_scored_count=ai_count,
            ai_scored_points=round(ai_pts, 2),
            ai_max_scorable_points=round(ai_max, 2),
            human_review_count=hr_count,
            human_review_points=round(hr_pts, 2),
            citation_unattributed_count=citation_unattributed,
        )


# ---------------------------------------------------------------------------
# 1.11 — ComplianceReportV2
# ---------------------------------------------------------------------------

_JUDGMENT_LABELS: Dict[str, str] = _DEFAULT_JUDGMENT_MAP


class ComplianceReportV2(BaseModel):
    """Report completo di check v2 (tabellari + discrezionali)."""
    tender: TenderInfo
    namespace: str
    summary: ComplianceSummaryV2
    tabular_results: List[ComplianceResult]
    discretionary_results: List[DiscretionaryResult]
    l01_check: Optional[L01CheckResult] = Field(
        default=None,
        description="Esito del controllo di coerenza L01→PDF. `used=False` se non richiesto.",
    )
    token_usage: Optional[Dict] = Field(
        default=None,
        description="Consumo token per-chiamata LLM + aggregato. Popolato solo quando debug=true.",
    )

    def to_markdown(self, judgment_map: Optional[Dict[str, str]] = None) -> str:
        """
        Genera la tabella di restituzione in formato Markdown.

        Formato rif.: docs/gare/Tabella tipo restituzione da IA.docx
        """
        jmap = judgment_map or _JUDGMENT_LABELS
        buf = io.StringIO()

        buf.write(f"# Valutazione offerta tecnica — {self.tender.lot_name}\n\n")
        buf.write(f"**Namespace operatore:** `{self.namespace}`\n\n")

        # Sezione 1: Requisiti tabellari
        if self.tabular_results:
            buf.write("## Requisiti minimi (conformità)\n\n")
            buf.write("| Requisito | Presenza | Documento | Pagina | Note |\n")
            buf.write("|-----------|----------|-----------|--------|------|\n")
            for r in self.tabular_results:
                presence = jmap.get(r.judgment, r.judgment)
                doc = r.evidence_document.replace("|", "\\|")
                page = str(r.evidence_page) if r.evidence_document else ""
                note = r.justification.replace("|", "\\|")
                req = r.requirement_text.replace("|", "\\|")
                buf.write(f"| {req} | {presence} | {doc} | {page} | {note} |\n")
            buf.write("\n")

        # Sezione 2: Criteri discrezionali
        if self.discretionary_results:
            buf.write("## Criteri discrezionali (punteggio qualitativo)\n\n")
            buf.write(
                "| ID | Criterio | Punteggio | Max | Documento | Pagina | Motivazione | Revisione umana |\n"
            )
            buf.write(
                "|----|----------|-----------|-----|-----------|--------|-------------|----------------|\n"
            )
            for d in self.discretionary_results:
                if d.human_review_required:
                    score_str = f"⚠ REVISIONE UMANA"
                elif d.score is not None:
                    score_str = f"{d.score:.2f}"
                elif d.measured_value:
                    score_str = f"Valore: {d.measured_value}"
                else:
                    score_str = "N/V"
                if not d.citation_attributed:
                    doc = "⚠ citazione non attribuita"
                    page = ""
                else:
                    doc = d.evidence_document.replace("|", "\\|")
                    page = str(d.evidence_page) if d.evidence_document else ""
                mot = d.motivation.replace("|", "\\|")
                text = d.criterion_text.replace("|", "\\|")
                hr_reason = (d.human_review_reason or "").replace("|", "\\|")
                buf.write(
                    f"| {d.criterion_id} | {text} | {score_str} | {d.max_points} "
                    f"| {doc} | {page} | {mot} | {hr_reason} |\n"
                )
            buf.write("\n")

        # Sezione L01 → PDF (solo se il controllo è stato eseguito)
        if self.l01_check and self.l01_check.used:
            l = self.l01_check
            buf.write("## Coerenza L01 → schede PDF\n\n")
            buf.write(
                f"**Prodotti L01:** {l.l01_products_total} | riscontrati nei PDF: {l.matched} "
                f"| mancanti: {l.missing_count}\n\n"
            )
            missing_items = [it for it in l.items if not it.present_in_pdf]
            if missing_items:
                buf.write("Prodotti L01 **non riscontrati** in alcuna scheda PDF:\n\n")
                buf.write("| Codice | Prodotto |\n|--------|----------|\n")
                for it in missing_items:
                    code = (it.code or "").replace("|", "\\|")
                    name = (it.name or "").replace("|", "\\|")
                    buf.write(f"| {code} | {name} |\n")
                buf.write("\n")
            else:
                buf.write("✓ Tutti i prodotti L01 risultano supportati da una scheda PDF.\n\n")

        # Riepilogo
        s = self.summary
        buf.write("## Riepilogo\n\n")
        if s.tabular.total > 0:
            buf.write(
                f"**Tabellari:** {s.tabular.compliant}/{s.tabular.total} conformi "
                f"(compliance rate {s.tabular.compliance_rate:.0%})\n\n"
            )
        if s.discretionary_total > 0:
            buf.write(
                f"**Discrezionali:** punteggio IA {s.ai_scored_points:.2f}/{s.ai_max_scorable_points:.2f} "
                f"| in attesa revisione umana: {s.human_review_count} criteri "
                f"({s.human_review_points:.2f} pt max)\n"
            )
            if s.citation_unattributed_count > 0:
                buf.write(
                    f"\n> ⚠ **Audit citazioni:** {s.citation_unattributed_count} criteri valutati "
                    f"senza una citazione documentale attribuibile. Il punteggio è stato comunque "
                    f"prodotto, ma il riferimento al documento non è affidabile: verificare manualmente.\n"
                )

        return buf.getvalue()


# ---------------------------------------------------------------------------
# 1.12 — Aggregate report (cross-operator comparison)
# ---------------------------------------------------------------------------

_VALID_OUTPUT_FORMATS = {"md", "docx", "pdf", "json"}


class ReportSource(BaseModel):
    """Sorgente di un report di check già eseguito (JSON di ComplianceReportV2)."""
    url: str = Field(..., description="URL del report JSON di un check v2 già eseguito.")
    operator_label: Optional[str] = Field(
        default=None,
        description="Etichetta esplicita dell'operatore economico. Se assente viene "
                    "derivata dal namespace (convenzione gara-{anno}-lotto{N}-{operatore}).",
    )


class AggregateReportRequest(BaseModel):
    """Richiesta di report aggregato comparativo tra più operatori."""
    sources: List[ReportSource] = Field(
        ..., min_length=1,
        description="Elenco dei report da combinare (almeno uno).",
    )
    output_format: str = Field(
        default="md",
        description="Formato di export: 'md', 'docx', 'pdf' o 'json'. "
                    "Per docx/pdf, se la libreria non è disponibile il fallback è 'md'.",
    )

    # Sintesi narrativa opzionale via LLM (default: sintesi deterministica dai numeri)
    synthesis_llm: bool = Field(
        default=False,
        description="Se True genera una sintesi narrativa per operatore tramite LLM "
                    "(richiede credenziali). Se False usa una sintesi deterministica.",
    )
    # Campi LLM — usati solo quando synthesis_llm=True
    llm: Optional[str] = Field(default="openai")
    gptkey: Optional[SecretStr] = Field(default=None)
    model: Union[str, LlmEmbeddingModel] = Field(default="gpt-4o-mini")
    embedding: Union[str, LlmEmbeddingModel] = Field(default="text-embedding-3-small")
    temperature: float = Field(default=0.0)
    top_p: Optional[float] = Field(default=1.0)
    max_tokens: int = Field(default=512)
    debug: bool = Field(default=False)
    id_project: Optional[str] = Field(default=None, description="Tiledesk project ID per analytics token.")
    request_id: Optional[str] = Field(default=None, description="ID richiesta Tiledesk per analytics.")

    @field_validator("output_format", mode="before")
    @classmethod
    def _normalize_format(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("output_format deve essere una stringa.")
        v = v.strip().lower()
        if v not in _VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"output_format '{v}' non valido. Ammessi: {sorted(_VALID_OUTPUT_FORMATS)}."
            )
        return v


class HumanReviewItem(BaseModel):
    """Singolo punto che richiede revisione umana, per l'operatore."""
    item_id: str
    item_type: str = Field(description="'tabular' oppure 'discretionary'.")
    reason: str


class OperatorScore(BaseModel):
    """Riga comparativa per un singolo operatore economico in un lotto."""
    operator_label: str
    namespace: str
    lot_id: str
    lot_name: str

    ai_scored_points: float = 0.0
    ai_max_scorable_points: float = 0.0
    tabular_total: int = 0
    tabular_compliant: int = 0
    tabular_compliance_rate: float = 0.0
    human_review_count: int = 0
    citation_unattributed_count: int = 0

    synthesis: str = ""
    human_review_items: List[HumanReviewItem] = Field(default_factory=list)

    # Dettaglio completo per la tabella per-operatore nel report finale
    tabular_results: List[ComplianceResult] = Field(default_factory=list)
    discretionary_results: List[DiscretionaryResult] = Field(default_factory=list)


class LotComparison(BaseModel):
    """Tabella comparativa degli operatori per un singolo lotto."""
    lot_id: str
    lot_name: str
    operators: List[OperatorScore] = Field(
        default_factory=list,
        description="Operatori ordinati per punteggio IA decrescente.",
    )


class AggregateReport(BaseModel):
    """Report aggregato: una comparazione per ogni lotto distinto."""
    lots: List[LotComparison] = Field(default_factory=list)
    total_operators: int = 0
    total_reports: int = 0
    token_usage: Optional[Dict] = Field(
        default=None,
        description="Consumo token della sintesi LLM (se synthesis_llm=true). Popolato solo quando debug=true.",
    )


# ---------------------------------------------------------------------------
# 1.13 — Bulk multi-operator evaluation (valutazione massiva per lotto)
# ---------------------------------------------------------------------------

class OperatorRef(BaseModel):
    """Riferimento a un operatore economico partecipante (un namespace = un OE)."""
    namespace: str = Field(..., description="Namespace del vector store dell'operatore economico.")
    operator_label: Optional[str] = Field(
        default=None,
        description="Etichetta dell'operatore mostrata nella tabella. Se assente si usa il namespace.",
    )
    l01_xlsx_url: Optional[str] = Field(
        default=None,
        description=(
            "URL dell'L01 DI QUESTO operatore ('L. 01 - <operatore>.xlsx'): in gara ogni OE "
            "deposita il proprio. Se assente si usa l'eventuale 'l01_xlsx_url' della richiesta."
        ),
    )


class BulkComplianceRequestV2(BaseModel):
    """
    Valutazione massiva di **un lotto** su **N operatori economici** (un namespace ciascuno).

    I requisiti del lotto sono forniti una sola volta (YAML inline/URL oppure xlsx URL,
    mutuamente esclusivi). Per ogni operatore viene eseguito il check v2; i criteri
    `proporzionale` vengono poi risolti confrontando tutti gli operatori (ampiezza di gamma).
    """
    # Requisiti del lotto (esattamente uno)
    requirements_yaml: Optional[str] = Field(default=None)
    requirements_yaml_url: Optional[str] = Field(default=None)
    requirements_xlsx_url: Optional[str] = Field(default=None)
    requirements_lot_id: Optional[str] = Field(
        default=None,
        description="lot_id del lotto da valutare quando l'xlsx contiene più lotti.",
    )
    l01_xlsx_url: Optional[str] = Field(
        default=None,
        description=(
            "URL L01 condiviso, usato come fallback per gli operatori che non indicano il "
            "proprio 'operators[].l01_xlsx_url'. Se fornito, l'operatore esegue anche il "
            "controllo di coerenza L01→PDF."
        ),
    )

    # Operatori economici partecipanti
    operators: List[OperatorRef] = Field(
        ..., min_length=1,
        description="Elenco degli operatori economici (almeno uno), un namespace ciascuno.",
    )

    output_format: str = Field(
        default="json",
        description="Formato di output: 'json' (BulkComplianceReport) o 'xlsx' (restituzione).",
    )
    max_concurrent_operators: int = Field(
        default=3, description="Numero massimo di operatori valutati in parallelo.",
    )

    min_confidence: float = Field(default=0.6)
    exclude_chiarimenti: bool = Field(default=True)
    capitolato_namespace: Optional[str] = Field(
        default=None,
        description=(
            "Namespace condiviso con capitolato/disciplinare, applicato a TUTTI gli operatori "
            "del lotto (stesso capitolato per tutti). Vedi ComplianceRequestV2.capitolato_namespace."
        ),
    )

    # Retrieval / engine (namespace arriva da ciascun operatore)
    engine: Engine
    embedding: Union[str, LlmEmbeddingModel] = Field(default="text-embedding-3-small")
    sparse_encoder: Union[str, TEIConfig, None] = Field(default="auto")  # Qdrant: the collection decides (bm25 when new); elsewhere splade
    top_k: int = Field(default=8)
    search_type: str = Field(default="similarity")

    # LLM (judge)
    llm: Optional[str] = Field(default="openai")
    gptkey: Optional[SecretStr] = Field(default=None)
    model: Union[str, LlmEmbeddingModel] = Field(default="gpt-4o-mini")
    temperature: float = Field(default=0.0)
    top_p: Optional[float] = Field(default=1.0)
    max_tokens: int = Field(default=512)
    debug: bool = Field(default=False)
    id_project: Optional[str] = Field(default=None, description="Tiledesk project ID per analytics token.")
    request_id: Optional[str] = Field(default=None, description="ID richiesta Tiledesk per analytics.")

    # Reranking
    reranking: Union[bool, TEIConfig, PineconeRerankerConfig] = Field(default=False)
    reranking_multiplier: int = Field(default=COMPLIANCE_RERANKING_MULTIPLIER)
    reranker_model: str = Field(default=COMPLIANCE_RERANKER_MODEL)

    max_concurrent_requirements: int = Field(default=3)

    @field_validator("output_format", mode="before")
    @classmethod
    def _normalize_format(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("output_format deve essere una stringa.")
        v = v.strip().lower()
        if v not in {"json", "xlsx"}:
            raise ValueError(f"output_format '{v}' non valido. Ammessi: ['json', 'xlsx'].")
        return v

    @model_validator(mode="after")
    def _validate_requirements_source(self) -> "BulkComplianceRequestV2":
        has_inline = bool(self.requirements_yaml and self.requirements_yaml.strip())
        has_url = bool(self.requirements_yaml_url and self.requirements_yaml_url.strip())
        has_xlsx = bool(self.requirements_xlsx_url and self.requirements_xlsx_url.strip())
        provided = sum([has_inline, has_url, has_xlsx])
        if provided > 1:
            raise ValueError(
                "'requirements_yaml', 'requirements_yaml_url' e 'requirements_xlsx_url' "
                "sono mutuamente esclusivi: fornire una sola sorgente."
            )
        if provided == 0:
            raise ValueError(
                "Fornire i requisiti del lotto via 'requirements_yaml', "
                "'requirements_yaml_url' oppure 'requirements_xlsx_url'."
            )
        return self

    def to_operator_request(self, operator: Union["OperatorRef", str]) -> "ComplianceRequestV2":
        """Build a single-operator ComplianceRequestV2 for *operator*.

        Accepts an OperatorRef (so the operator's own L01 wins over the shared one) or
        a bare namespace string, kept for existing callers.
        """
        if isinstance(operator, str):
            namespace, l01_xlsx_url = operator, self.l01_xlsx_url
        else:
            namespace = operator.namespace
            l01_xlsx_url = operator.l01_xlsx_url or self.l01_xlsx_url
        return ComplianceRequestV2(
            requirements_yaml=self.requirements_yaml,
            requirements_yaml_url=self.requirements_yaml_url,
            requirements_xlsx_url=self.requirements_xlsx_url,
            requirements_lot_id=self.requirements_lot_id,
            l01_xlsx_url=l01_xlsx_url,
            min_confidence=self.min_confidence,
            exclude_chiarimenti=self.exclude_chiarimenti,
            capitolato_namespace=self.capitolato_namespace,
            namespace=namespace,
            engine=self.engine,
            embedding=self.embedding,
            sparse_encoder=self.sparse_encoder,
            top_k=self.top_k,
            search_type=self.search_type,
            llm=self.llm,
            gptkey=self.gptkey,
            model=self.model,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            debug=self.debug,
            id_project=self.id_project,
            request_id=self.request_id,
            reranking=self.reranking,
            reranking_multiplier=self.reranking_multiplier,
            reranker_model=self.reranker_model,
            max_concurrent_requirements=self.max_concurrent_requirements,
        )


class BulkOperatorReport(BaseModel):
    """Esito del check di un singolo operatore all'interno della valutazione massiva."""
    namespace: str
    operator_label: str
    report: ComplianceReportV2


class BulkComplianceReport(BaseModel):
    """Report della valutazione massiva di un lotto su N operatori."""
    lot_id: str
    lot_name: str
    operators: List[BulkOperatorReport] = Field(default_factory=list)
    token_usage: Optional[Dict] = Field(
        default=None,
        description="Consumo token aggregato su tutti gli operatori. Popolato solo quando debug=true.",
    )

    @computed_field(return_type=int)
    @property
    def total_operators(self) -> int:
        return len(self.operators)
