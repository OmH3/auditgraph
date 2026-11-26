"""Unit tests for SEC EDGAR client using deterministic mock transport."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from auditgraph.core.exceptions import SecEdgarError
from auditgraph.ingestion.loaders.sec_edgar import SecEdgarClient, normalize_cik


def _mock_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            payload = {
                "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
            }
            return httpx.Response(200, text=json.dumps(payload))

        if url.endswith("CIK0000320193.json") and "submissions" in url:
            payload = {
                "filings": {
                    "recent": {
                        "form": ["8-K", "10-K", "10-Q"],
                        "accessionNumber": [
                            "0000320193-25-000001",
                            "0000320193-25-000010",
                            "0000320193-25-000020",
                        ],
                        "filingDate": ["2025-10-01", "2025-11-01", "2025-08-01"],
                        "reportDate": ["2025-09-27", "2025-09-27", "2025-06-28"],
                        "primaryDocument": ["a8k.htm", "aapl-20250927.htm", "aapl-20250628.htm"],
                    }
                }
            }
            return httpx.Response(200, text=json.dumps(payload))

        if url.endswith("CIK0000320193.json") and "companyfacts" in url:
            payload = {
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "val": 391035000000,
                                        "start": "2023-10-01",
                                        "end": "2024-09-28",
                                        "fy": 2024,
                                        "fp": "FY",
                                        "form": "10-K",
                                        "filed": "2024-11-01",
                                    }
                                ]
                            }
                        }
                    }
                }
            }
            return httpx.Response(200, text=json.dumps(payload))

        if "Archives/edgar/data" in url:
            return httpx.Response(200, content=b"<html><body>10-K Content</body></html>")

        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_normalize_cik_pads_to_ten_digits() -> None:
    """Verify CIK normalization pads integers and rejects invalid inputs."""
    assert normalize_cik(320193) == "0000320193"
    assert normalize_cik("00320193") == "0000320193"
    with pytest.raises(SecEdgarError):
        normalize_cik("not-a-cik")


def test_lookup_list_filings_and_facts(tmp_path: Path) -> None:
    """Verify ticker lookup, filing filtering, XBRL Decimal parsing, and download."""
    with SecEdgarClient(min_request_interval=0.0, transport=_mock_transport()) as client:
        company = client.lookup_cik("aapl")
        assert company.cik == "0000320193"
        assert company.ticker == "AAPL"

        filings = client.list_filings(company.cik, forms=("10-K",))
        assert len(filings) == 1
        assert filings[0].form == "10-K"
        assert filings[0].filing_date == date(2025, 11, 1)

        facts = client.fetch_company_facts(company.cik, concepts=["Revenues"])
        assert len(facts) == 1
        assert facts[0].value == Decimal("391035000000")
        assert facts[0].fiscal_period == "FY"

        path, checksum = client.download_filing(filings[0], tmp_path)
        assert path.exists()
        assert len(checksum) == 64
