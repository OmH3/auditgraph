"""Financial metric, period, and accounting-basis normalization."""

import re

from auditgraph.core.schemas import Claim

_METRIC_ALIASES: dict[str, str] = {
    "sales": "revenue",
    "revenues": "revenue",
    "total_revenue": "revenue",
    "net_sales": "revenue",
    "top_line": "revenue",
    "operating_profit": "operating_income",
    "ebit": "operating_income",
    "opex": "operating_expenses",
    "net_profit": "net_income",
    "earnings": "net_income",
    "fcf": "free_cash_flow",
    "long_term_debt": "debt",
    "total_debt": "debt",
}

_FY_Q_RE = re.compile(r"(?:FY\s*(\d{4})\s*[-/]?\s*(Q[1-4]))|(?:(Q[1-4])\s*(?:FY)?\s*(\d{4}))", re.I)
_FY_ONLY_RE = re.compile(r"\bFY\s*(\d{4})\b", re.I)


def canonicalize_metric(raw_metric: str | None) -> str | None:
    """Map common executive metric phrasing to canonical AuditGraph identifiers."""
    if raw_metric is None:
        return None
    cleaned = re.sub(r"[\s\-]+", "_", raw_metric.strip().lower())
    return _METRIC_ALIASES.get(cleaned, cleaned)


def resolve_fiscal_period(
    raw_period: str | None,
    reference_period: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve explicit or relative period mentions to (fiscal_period, comparison_period)."""
    if raw_period is None:
        if reference_period:
            return reference_period, _infer_prior_period(reference_period)
        return None, None

    text = raw_period.strip()
    fyq = _FY_Q_RE.search(text)
    if fyq:
        year = fyq.group(1) or fyq.group(4)
        quarter = (fyq.group(2) or fyq.group(3)).upper()
        resolved = f"FY{year}-{quarter}"
        return resolved, _infer_prior_period(resolved)

    fy_only = _FY_ONLY_RE.search(text)
    if fy_only:
        resolved = f"FY{fy_only.group(1)}"
        return resolved, _infer_prior_period(resolved)

    lower = text.lower()
    if lower in {"yoy", "year-over-year", "prior year", "same quarter last year", "this quarter"}:
        if reference_period:
            return reference_period, _infer_prior_period(reference_period)
        return None, None

    if lower in {"qoq", "quarter-over-quarter", "last quarter"} and reference_period:
        return reference_period, _infer_previous_quarter(reference_period)

    return text, None


def _infer_prior_period(period: str) -> str | None:
    m = re.match(r"^FY(\d{4})(?:-(Q[1-4]))?$", period)
    if not m:
        return None
    prior_year = int(m.group(1)) - 1
    if m.group(2):
        return f"FY{prior_year}-{m.group(2)}"
    return f"FY{prior_year}"


def _infer_previous_quarter(period: str) -> str | None:
    m = re.match(r"^FY(\d{4})-Q([1-4])$", period)
    if not m:
        return None
    year = int(m.group(1))
    q = int(m.group(2))
    if q == 1:
        return f"FY{year - 1}-Q4"
    return f"FY{year}-Q{q - 1}"


def normalize_claim(claim: Claim, reference_period: str | None = None) -> Claim:
    """Return a normalized copy of a Claim with canonical metric, periods, and flags."""
    norm = claim.model_copy(deep=True)
    norm.metric = canonicalize_metric(norm.metric)
    resolved_fp, resolved_comp = resolve_fiscal_period(norm.fiscal_period, reference_period)
    norm.fiscal_period = resolved_fp
    if norm.comparison_period is None:
        norm.comparison_period = resolved_comp

    flags = [f for f in norm.ambiguity_flags if f != "missing_explicit_period"]
    if norm.fiscal_period is None and "unresolved_period" not in flags:
        flags.append("unresolved_period")
    norm.ambiguity_flags = flags
    return norm
