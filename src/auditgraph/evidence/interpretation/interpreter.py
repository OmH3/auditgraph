"""Evidence interpretation: extract comparable Decimal figures from retrieved evidence."""

import re
from decimal import Decimal, InvalidOperation
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, Field

from auditgraph.core.enums import AccountingBasis
from auditgraph.core.schemas import Claim, Evidence
from auditgraph.ingestion.loaders.sec_edgar import XbrlFact
from auditgraph.security.sanitizer import sanitize_untrusted_text
from auditgraph.verification.calculations.engine import scale_to_base_usd

_METRIC_LABEL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "revenue": ("total revenue", "net sales", "revenues", "revenue", "sales"),
    "operating_income": ("operating income", "operating profit", "ebit"),
    "operating_margin": ("operating margin", "operating profit margin"),
    "gross_margin": ("gross margin",),
    "operating_expenses": ("operating expenses", "total operating expenses", "opex"),
    "net_income": ("net income", "net profit"),
    "free_cash_flow": ("free cash flow", "fcf"),
    "debt": ("long-term debt", "total debt", "debt"),
}

_NUM_TOKEN_RE = re.compile(
    r"(\$?\s*-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|billion|million|thousand|B|M|K)?",
    re.IGNORECASE,
)


class ExtractedPeriodFigures(BaseModel):
    """Comparable financial figures extracted from evidence for deterministic math."""

    metric: str
    prior_value: Decimal | None = None
    current_value: Decimal | None = None
    prior_period: str | None = None
    current_period: str | None = None
    unit: str = "usd"
    basis: AccountingBasis = AccountingBasis.UNKNOWN
    currency: str = "USD"
    evidence_ids: list[UUID] = Field(default_factory=list)
    security_flags: list[str] = Field(default_factory=list)


class EvidenceInterpreter(Protocol):
    """Protocol for interpreting retrieved text/visual/XBRL evidence."""

    def interpret(
        self,
        claim: Claim,
        evidences: list[Evidence],
        xbrl_facts: list[XbrlFact] | None = None,
    ) -> ExtractedPeriodFigures | None:
        """Extract comparable prior/current figures from retrieved evidence."""
        ...


class DeterministicTableEvidenceInterpreter:
    """Extracts exact Decimal figures from structured tables, passages, and XBRL facts."""

    def interpret(
        self,
        claim: Claim,
        evidences: list[Evidence],
        xbrl_facts: list[XbrlFact] | None = None,
    ) -> ExtractedPeriodFigures | None:
        """Parse retrieved evidence into comparable prior and current Decimal figures."""
        if not claim.metric:
            return None

        aliases = _METRIC_LABEL_SYNONYMS.get(claim.metric, (claim.metric.replace("_", " "),))
        all_flags: list[str] = []

        for ev in evidences:
            sanitized, flags = sanitize_untrusted_text(ev.content)
            all_flags.extend(flags)
            parsed = self._parse_evidence_block(
                text=sanitized,
                metric=claim.metric,
                aliases=aliases,
                evidence_id=ev.id,
                default_period=claim.fiscal_period,
                default_comp=claim.comparison_period,
                security_flags=all_flags,
            )
            if parsed is not None:
                return parsed

        if xbrl_facts:
            xbrl_parsed = self._from_xbrl_facts(claim, xbrl_facts, evidences)
            if xbrl_parsed is not None:
                return xbrl_parsed

        return None

    def _parse_evidence_block(
        self,
        text: str,
        metric: str,
        aliases: tuple[str, ...],
        evidence_id: UUID,
        default_period: str | None,
        default_comp: str | None,
        security_flags: list[str],
    ) -> ExtractedPeriodFigures | None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        header_periods = self._detect_header_periods(lines)
        basis = self._detect_basis(text)

        for line in lines:
            lower = line.lower()
            if not any(alias in lower for alias in aliases):
                continue

            # Strip leading markdown table pipes/labels so numbers are parsed cleanly
            numbers = self._extract_numbers_after_label(line, aliases)
            if len(numbers) >= 2:
                prior_val, prior_unit = numbers[0]
                curr_val, curr_unit = numbers[1]
                unit = curr_unit if curr_unit == prior_unit else "usd"
                if unit.startswith("usd") or prior_unit.startswith("usd"):
                    prior_val, _ = scale_to_base_usd(prior_val, prior_unit)
                    curr_val, unit = scale_to_base_usd(curr_val, curr_unit)
                return ExtractedPeriodFigures(
                    metric=metric,
                    prior_value=prior_val,
                    current_value=curr_val,
                    prior_period=header_periods[0] if len(header_periods) >= 2 else default_comp,
                    current_period=(
                        header_periods[-1] if len(header_periods) >= 2 else default_period
                    ),
                    unit=unit,
                    basis=basis,
                    evidence_ids=[evidence_id],
                    security_flags=security_flags,
                )
        return None

    @staticmethod
    def _detect_header_periods(lines: list[str]) -> list[str]:
        period_pattern = re.compile(
            r"\b((?:FY\s*\d{4}(?:\s*[-/]?\s*Q[1-4])?)|(?:Q[1-4]\s*\d{4}))\b", re.I
        )
        for line in lines[:4]:
            matches = period_pattern.findall(line)
            if len(matches) >= 2:
                return [re.sub(r"\s+", "", m).upper() for m in matches]
        return []

    @staticmethod
    def _extract_numbers_after_label(
        line: str, aliases: tuple[str, ...]
    ) -> list[tuple[Decimal, str]]:
        lower = line.lower()
        start_idx = 0
        for alias in aliases:
            pos = lower.find(alias)
            if pos != -1:
                start_idx = pos + len(alias)
                break
        tail = line[start_idx:]

        results: list[tuple[Decimal, str]] = []
        for match in _NUM_TOKEN_RE.finditer(tail):
            raw_num = match.group(1).replace("$", "").replace(",", "").strip()
            raw_unit = (match.group(2) or "").lower()
            try:
                val = Decimal(raw_num)
            except InvalidOperation:
                continue
            if raw_unit == "%":
                unit = "percent"
            elif raw_unit in {"b", "billion"}:
                unit = "usd_billions"
            elif raw_unit in {"m", "million"}:
                unit = "usd_millions"
            elif raw_unit in {"k", "thousand"}:
                unit = "usd_thousands"
            elif "$" in match.group(1):
                unit = "usd"
            else:
                unit = "usd"
            results.append((val, unit))
        return results

    @staticmethod
    def _detect_basis(text: str) -> AccountingBasis:
        lower = text.lower()
        if "non-gaap" in lower or "non gaap" in lower:
            return AccountingBasis.NON_GAAP
        if "adjusted" in lower:
            return AccountingBasis.ADJUSTED
        if "gaap" in lower or "consolidated statements" in lower:
            return AccountingBasis.GAAP
        return AccountingBasis.UNKNOWN

    @staticmethod
    def _from_xbrl_facts(
        claim: Claim,
        facts: list[XbrlFact],
        evidences: list[Evidence],
    ) -> ExtractedPeriodFigures | None:
        xbrl_concepts = {
            "revenue": {
                "Revenues",
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet",
            },
            "operating_income": {"OperatingIncomeLoss"},
            "net_income": {"NetIncomeLoss"},
        }.get(claim.metric or "", set())
        if not xbrl_concepts:
            return None

        matched = sorted(
            [f for f in facts if f.concept in xbrl_concepts and f.unit == "USD"],
            key=lambda f: f.end_date,
        )
        if len(matched) < 2:
            return None
        prior, curr = matched[-2], matched[-1]
        ev_ids = [ev.id for ev in evidences[:1]]
        return ExtractedPeriodFigures(
            metric=claim.metric or "unknown",
            prior_value=prior.value,
            current_value=curr.value,
            prior_period=f"FY{prior.fiscal_year}" if prior.fiscal_year else None,
            current_period=f"FY{curr.fiscal_year}" if curr.fiscal_year else None,
            unit="usd",
            basis=AccountingBasis.GAAP,
            evidence_ids=ev_ids,
        )
