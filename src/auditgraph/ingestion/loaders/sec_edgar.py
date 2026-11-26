"""SEC EDGAR API client for filing metadata, XBRL facts, and document downloads."""

import hashlib
import logging
import time
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from auditgraph.config.settings import get_settings
from auditgraph.core.exceptions import SecEdgarError
from auditgraph.core.schemas import Company

logger = logging.getLogger("auditgraph.ingestion.sec_edgar")

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"


class SecFilingMetadata(BaseModel):
    """Metadata for a single SEC filing from the submissions API."""

    cik: str
    accession_number: str
    form: str
    filing_date: date
    report_date: date | None = None
    primary_document: str
    document_url: str


class XbrlFact(BaseModel):
    """Normalized XBRL financial fact from SEC companyfacts JSON."""

    concept: str
    unit: str
    value: Decimal
    start_date: date | None = None
    end_date: date
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    form: str
    filed_date: date


def normalize_cik(cik: str | int) -> str:
    """Zero-pad a CIK to 10 digits as required by SEC EDGAR endpoints."""
    digits = str(cik).strip().lstrip("0") or "0"
    if not digits.isdigit() or len(digits) > 10:
        raise SecEdgarError(f"Invalid CIK value: {cik!r}")
    return digits.zfill(10)


class SecEdgarClient:
    """Rate-limited, timeout-safe client for public SEC EDGAR APIs."""

    def __init__(
        self,
        user_agent: str | None = None,
        timeout_seconds: float = 20.0,
        min_request_interval: float = 0.15,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings = get_settings()
        self._user_agent = user_agent or settings.sec_user_agent
        self._min_interval = min_request_interval
        self._last_request_ts = 0.0
        self._client = httpx.Client(
            headers={
                "User-Agent": self._user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=timeout_seconds,
            transport=transport,
            follow_redirects=True,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "SecEdgarClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_json(self, url: str) -> dict[str, Any]:
        """Fetch JSON with polite rate limiting and structured error handling."""
        self._throttle()
        try:
            response = self._client.get(url)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise SecEdgarError(f"Expected JSON object from {url}")
            return data
        except httpx.HTTPError as exc:
            logger.error("SEC EDGAR HTTP error for %s: %s", url, exc)
            raise SecEdgarError(f"Failed SEC EDGAR request to {url}: {exc}") from exc
        except ValueError as exc:
            logger.error("SEC EDGAR JSON parse error for %s: %s", url, exc)
            raise SecEdgarError(f"Invalid JSON from {url}: {exc}") from exc

    def _throttle(self) -> None:
        """Enforce SEC's polite request rate limit (<10 req/s)."""
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def lookup_cik(self, ticker: str) -> Company:
        """Resolve a stock ticker (e.g. 'AAPL') to a Company with 10-digit CIK."""
        target = ticker.strip().upper()
        data = self._get_json(SEC_TICKERS_URL)
        for entry in data.values():
            if isinstance(entry, dict) and str(entry.get("ticker", "")).upper() == target:
                cik = normalize_cik(entry["cik_str"])
                return Company(
                    name=str(entry.get("title", target)),
                    ticker=target,
                    cik=cik,
                )
        raise SecEdgarError(f"Ticker {target!r} not found in SEC company_tickers.json")

    def list_filings(
        self,
        cik: str,
        forms: tuple[str, ...] = ("10-K", "10-Q"),
        limit: int = 10,
    ) -> list[SecFilingMetadata]:
        """Return recent SEC filings for a CIK filtered by form type."""
        padded_cik = normalize_cik(cik)
        cik_int = str(int(padded_cik))
        data = self._get_json(SEC_SUBMISSIONS_URL.format(cik=padded_cik))

        try:
            recent = data["filings"]["recent"]
            form_list: list[str] = recent["form"]
            accn_list: list[str] = recent["accessionNumber"]
            filing_dates: list[str] = recent["filingDate"]
            report_dates: list[str] = recent["reportDate"]
            primary_docs: list[str] = recent["primaryDocument"]
        except (KeyError, TypeError) as exc:
            raise SecEdgarError(f"Unexpected submissions payload for CIK {padded_cik}") from exc

        results: list[SecFilingMetadata] = []
        for idx, form in enumerate(form_list):
            if form not in forms:
                continue
            accn = accn_list[idx]
            accn_nodash = accn.replace("-", "")
            primary_doc = primary_docs[idx]
            report_raw = report_dates[idx]
            results.append(
                SecFilingMetadata(
                    cik=padded_cik,
                    accession_number=accn,
                    form=form,
                    filing_date=date.fromisoformat(filing_dates[idx]),
                    report_date=date.fromisoformat(report_raw) if report_raw else None,
                    primary_document=primary_doc,
                    document_url=f"{SEC_ARCHIVES_BASE}/{cik_int}/{accn_nodash}/{primary_doc}",
                )
            )
            if len(results) >= limit:
                break
        return results

    def fetch_company_facts(
        self,
        cik: str,
        concepts: list[str] | None = None,
        taxonomy: str = "us-gaap",
    ) -> list[XbrlFact]:
        """Fetch structured XBRL facts for a company, optionally filtered by concept."""
        padded_cik = normalize_cik(cik)
        data = self._get_json(SEC_COMPANY_FACTS_URL.format(cik=padded_cik))

        taxonomy_facts = data.get("facts", {}).get(taxonomy, {})
        if not isinstance(taxonomy_facts, dict):
            return []

        target_concepts = concepts if concepts is not None else list(taxonomy_facts.keys())
        parsed: list[XbrlFact] = []

        for concept in target_concepts:
            concept_data = taxonomy_facts.get(concept)
            if not isinstance(concept_data, dict):
                continue
            units = concept_data.get("units", {})
            for unit_name, entries in units.items():
                if not isinstance(entries, list):
                    continue
                for item in entries:
                    fact = self._parse_xbrl_item(concept, unit_name, item)
                    if fact is not None:
                        parsed.append(fact)

        return parsed

    @staticmethod
    def _parse_xbrl_item(concept: str, unit: str, item: dict[str, Any]) -> XbrlFact | None:
        """Parse a single XBRL observation into a typed XbrlFact, skipping malformed rows."""
        try:
            raw_val = item.get("val")
            if raw_val is None:
                return None
            value = Decimal(str(raw_val))
            end_raw = item.get("end")
            filed_raw = item.get("filed")
            form = item.get("form")
            if not (end_raw and filed_raw and form):
                return None
            start_raw = item.get("start")
            fy_raw = item.get("fy")
            return XbrlFact(
                concept=concept,
                unit=unit,
                value=value,
                start_date=date.fromisoformat(start_raw) if start_raw else None,
                end_date=date.fromisoformat(end_raw),
                fiscal_year=int(fy_raw) if fy_raw is not None else None,
                fiscal_period=str(item["fp"]) if item.get("fp") else None,
                form=str(form),
                filed_date=date.fromisoformat(filed_raw),
            )
        except (InvalidOperation, ValueError, TypeError):
            return None

    def download_filing(self, filing: SecFilingMetadata, dest_dir: Path) -> tuple[Path, str]:
        """Download a filing document to dest_dir and return (local_path, sha256_checksum)."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        safe_name = (
            f"{filing.cik}_{filing.form}_{filing.accession_number}_{filing.primary_document}"
        )
        target_path = dest_dir / safe_name

        if target_path.exists():
            existing_bytes = target_path.read_bytes()
            return target_path, hashlib.sha256(existing_bytes).hexdigest()

        self._throttle()
        try:
            response = self._client.get(filing.document_url)
            response.raise_for_status()
            content = response.content
            checksum = hashlib.sha256(content).hexdigest()
            target_path.write_bytes(content)
            return target_path, checksum
        except httpx.HTTPError as exc:
            logger.error("Failed downloading %s: %s", filing.document_url, exc)
            raise SecEdgarError(f"Failed downloading {filing.document_url}: {exc}") from exc
