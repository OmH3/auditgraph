"""Atomic claim extraction from earnings call transcripts and presentations."""

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel, Field

from auditgraph.core.enums import AccountingBasis, ClaimType
from auditgraph.core.exceptions import ExtractionError
from auditgraph.core.schemas import Claim

_SPEAKER_LINE_RE = re.compile(r"^\s*([A-Z][A-Za-z .'\-]+(?:\s*[-—]\s*[A-Za-z /&]+)?)\s*:\s*(.+)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(
    r",\s*(?:and\s+|while\s+)?|\s+while\s+|\s+and\s+"
    r"(?=[a-z\-]+(?:\s+[a-z\-]+){0,3}\s+"
    r"(?:grew|increased|declined|fell|expanded|rose|dropped|improved))",
    re.IGNORECASE,
)
_PCT_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(%|percent\b|percentage\s+points?\b|bps\b)",
    re.IGNORECASE,
)
_DOLLAR_RE = re.compile(
    r"\$\s*(-?\d+(?:\.\d+)?)\s*(billion|million|thousand|B|M|K)?\b",
    re.IGNORECASE,
)
_PERIOD_RE = re.compile(
    r"\b((?:FY\s*\d{4}(?:\s*[-/]?\s*Q[1-4])?)|(?:Q[1-4]\s*(?:FY)?\s*\d{4})|"
    r"(?:year-over-year|YoY|quarter-over-quarter|QoQ|last quarter|"
    r"prior year|same quarter last year|this quarter))\b",
    re.IGNORECASE,
)

_METRIC_KEYWORDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:operating\s+margin|operating\s+margins)\b", re.I), "operating_margin"),
    (re.compile(r"\b(?:gross\s+margin|gross\s+margins)\b", re.I), "gross_margin"),
    (re.compile(r"\b(?:operating\s+income|operating\s+profit|ebit)\b", re.I), "operating_income"),
    (re.compile(r"\b(?:operating\s+expenses|opex)\b", re.I), "operating_expenses"),
    (re.compile(r"\b(?:free\s+cash\s+flow|fcf)\b", re.I), "free_cash_flow"),
    (re.compile(r"\b(?:net\s+income|net\s+profit|earnings)\b", re.I), "net_income"),
    (re.compile(r"\b(?:long-term\s+debt|total\s+debt|debt)\b", re.I), "debt"),
    (re.compile(r"\b(?:revenue|revenues|sales|top\s+line)\b", re.I), "revenue"),
]


class ExtractedClaimDraft(BaseModel):
    """Intermediate schema produced by an extraction backend."""

    source_span: str
    speaker: str | None = None
    original_statement: str
    atomic_statement: str
    claim_type: ClaimType
    metric: str | None = None
    reported_value: Decimal | None = None
    expected_unit: str | None = None
    fiscal_period: str | None = None
    comparison_period: str | None = None
    basis: AccountingBasis = AccountingBasis.UNKNOWN
    ambiguity_flags: list[str] = Field(default_factory=list)


class LLMClaimExtractionBackend(Protocol):
    """Pluggable LLM structured-output extraction backend."""

    def extract(
        self,
        transcript_text: str,
        company_name: str,
        context: dict[str, Any] | None = None,
    ) -> list[ExtractedClaimDraft]:
        """Extract structured atomic claim drafts from transcript text."""
        ...


class RuleBasedClaimExtractor:
    """Deterministic atomic claim extractor for transcripts without LLM dependency."""

    def extract(
        self,
        transcript_text: str,
        company_name: str = "",
        context: dict[str, Any] | None = None,
    ) -> list[ExtractedClaimDraft]:
        """Split speaker turns into sentences and atomic verifiable claims."""
        del company_name, context
        drafts: list[ExtractedClaimDraft] = []
        current_speaker: str | None = None

        for line_no, raw_line in enumerate(transcript_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue

            speaker_match = _SPEAKER_LINE_RE.match(line)
            if speaker_match:
                current_speaker = speaker_match.group(1).strip()
                utterance = speaker_match.group(2).strip()
            else:
                utterance = line

            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(utterance) if s.strip()]
            for sent_idx, sentence in enumerate(sentences, start=1):
                clauses = self._split_atomic_clauses(sentence)

                for clause_idx, clause in enumerate(clauses, start=1):
                    draft = self._parse_clause(
                        clause=clause,
                        original_statement=sentence,
                        speaker=current_speaker,
                        source_span=f"line:{line_no},sent:{sent_idx},clause:{clause_idx}",
                    )
                    if draft is not None:
                        drafts.append(draft)
        return drafts

    def _split_atomic_clauses(self, sentence: str) -> list[str]:
        """Split compound sentences into atomic clauses while keeping period prefixes attached."""
        raw_parts = [c.strip(" ,;") for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip(" ,;")]
        if len(raw_parts) <= 1:
            return [sentence]

        merged: list[str] = []
        pending_prefix = ""
        for part in raw_parts:
            candidate = f"{pending_prefix}, {part}".strip(", ") if pending_prefix else part
            has_metric = self._detect_metric(candidate) is not None
            val, _ = self._extract_value_and_unit(candidate)
            if not has_metric and val is None:
                pending_prefix = candidate
            else:
                merged.append(candidate)
                pending_prefix = ""
        if pending_prefix:
            if merged:
                merged[-1] = f"{merged[-1]}, {pending_prefix}"
            else:
                merged.append(pending_prefix)
        return merged or [sentence]

    def _parse_clause(
        self,
        clause: str,
        original_statement: str,
        speaker: str | None,
        source_span: str,
    ) -> ExtractedClaimDraft | None:
        metric = self._detect_metric(clause)
        value, unit = self._extract_value_and_unit(clause)
        period_match = _PERIOD_RE.search(clause) or _PERIOD_RE.search(original_statement)
        raw_period = period_match.group(1) if period_match else None
        basis = self._detect_basis(clause)

        lower = clause.lower()
        is_qualitative = value is None and metric is None and any(
            kw in lower
            for kw in ("stronger than ever", "well positioned", "excited", "confident", "momentum")
        )

        if metric is None and value is None and not is_qualitative:
            return None

        if is_qualitative:
            claim_type = ClaimType.QUALITATIVE
        elif value is not None:
            claim_type = ClaimType.NUMERICAL
        elif "consecutive" in lower or "trend" in lower:
            claim_type = ClaimType.TREND
        elif any(
            w in lower for w in ("higher", "lower", "exceeded", "declined", "grew", "expanded")
        ):
            claim_type = ClaimType.COMPARATIVE
        else:
            claim_type = ClaimType.DISCLOSURE

        # Preserve sign for negative/decline statements
        if value is not None and value > 0 and any(
            neg in lower for neg in ("fell", "declined", "decreased", "dropped", "reduced", "down")
        ):
            value = -value

        flags: list[str] = []
        if claim_type == ClaimType.QUALITATIVE:
            flags.append("subjective_qualitative_claim")
        if raw_period is None and claim_type != ClaimType.QUALITATIVE:
            flags.append("missing_explicit_period")

        return ExtractedClaimDraft(
            source_span=source_span,
            speaker=speaker,
            original_statement=original_statement,
            atomic_statement=clause,
            claim_type=claim_type,
            metric=metric,
            reported_value=value,
            expected_unit=unit,
            fiscal_period=raw_period,
            basis=basis,
            ambiguity_flags=flags,
        )

    @staticmethod
    def _detect_metric(text: str) -> str | None:
        for pattern, canonical in _METRIC_KEYWORDS:
            if pattern.search(text):
                return canonical
        return None

    @staticmethod
    def _extract_value_and_unit(text: str) -> tuple[Decimal | None, str | None]:
        pct_match = _PCT_RE.search(text)
        if pct_match:
            try:
                val = Decimal(pct_match.group(1))
                raw_u = pct_match.group(2).lower()
                if "point" in raw_u:
                    return val, "percentage_points"
                if "bps" in raw_u:
                    return val / Decimal("100"), "percentage_points"
                return val, "percent"
            except InvalidOperation:
                return None, None

        dollar_match = _DOLLAR_RE.search(text)
        if dollar_match:
            try:
                val = Decimal(dollar_match.group(1))
                scale = (dollar_match.group(2) or "").lower()
                unit_map = {
                    "b": "usd_billions",
                    "billion": "usd_billions",
                    "m": "usd_millions",
                    "million": "usd_millions",
                    "k": "usd_thousands",
                    "thousand": "usd_thousands",
                    "": "usd",
                }
                return val, unit_map.get(scale, "usd")
            except InvalidOperation:
                return None, None
        return None, None

    @staticmethod
    def _detect_basis(text: str) -> AccountingBasis:
        lower = text.lower()
        if "non-gaap" in lower or "non gaap" in lower:
            return AccountingBasis.NON_GAAP
        if "constant currency" in lower:
            return AccountingBasis.CONSTANT_CURRENCY
        if "adjusted" in lower:
            return AccountingBasis.ADJUSTED
        if "gaap" in lower:
            return AccountingBasis.GAAP
        return AccountingBasis.UNKNOWN


class ClaimExtractor:
    """Coordinates atomic claim extraction with pluggable LLM or rule-based backend."""

    def __init__(
        self,
        backend: LLMClaimExtractionBackend | None = None,
        max_retries: int = 2,
    ) -> None:
        self._backend: LLMClaimExtractionBackend = backend or RuleBasedClaimExtractor()
        self._max_retries = max_retries

    def extract_claims(
        self,
        transcript_text: str,
        audit_id: UUID,
        source_document_id: UUID,
        company_name: str = "",
        context: dict[str, Any] | None = None,
    ) -> list[Claim]:
        """Extract schema-validated Claim objects from a transcript."""
        last_exc: Exception | None = None
        for _ in range(self._max_retries + 1):
            try:
                drafts = self._backend.extract(transcript_text, company_name, context)
                return [
                    Claim(
                        audit_id=audit_id,
                        source_document_id=source_document_id,
                        source_span=d.source_span,
                        speaker=d.speaker,
                        original_statement=d.original_statement,
                        atomic_statement=d.atomic_statement,
                        claim_type=d.claim_type,
                        metric=d.metric,
                        reported_value=d.reported_value,
                        expected_unit=d.expected_unit,
                        fiscal_period=d.fiscal_period,
                        comparison_period=d.comparison_period,
                        basis=d.basis,
                        ambiguity_flags=list(d.ambiguity_flags),
                    )
                    for d in drafts
                ]
            except Exception as exc:
                last_exc = exc
        raise ExtractionError(f"Claim extraction failed after retries: {last_exc}") from last_exc
