"""Canonical JSON and self-contained HTML audit report generation."""

from datetime import UTC, datetime
from uuid import UUID

from pydantic import BaseModel, Field

from auditgraph.core.enums import VerdictStatus
from auditgraph.core.exceptions import ReportError
from auditgraph.core.schemas import Calculation, Claim, Company, Evidence, Verification
from auditgraph.persistence.repositories.store import AuditRepository
from auditgraph.security.sanitizer import escape_html


class AuditSummary(BaseModel):
    """Aggregate verdict breakdown for an audit run."""

    total_claims: int
    supported: int
    contradicted: int
    insufficient_evidence: int
    ambiguous: int
    not_verifiable: int


class ClaimFinding(BaseModel):
    """Complete evidence-backed finding for one claim."""

    claim: Claim
    verification: Verification
    calculation: Calculation | None = None
    evidences: list[Evidence] = Field(default_factory=list)


class AuditReport(BaseModel):
    """Canonical structured audit report."""

    audit_id: UUID
    company: Company
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    summary: AuditSummary
    findings: list[ClaimFinding] = Field(default_factory=list)


def build_audit_report(audit_id: UUID, repo: AuditRepository) -> AuditReport:
    """Assemble the canonical AuditReport from persisted claims and verifications."""
    audit_run = repo.get_audit_run(audit_id)
    if audit_run is None:
        raise ReportError(f"Audit run {audit_id} not found")

    company = repo.get_company(audit_run.company_id)
    if company is None:
        raise ReportError(f"Company {audit_run.company_id} not found")

    claims = repo.get_claims_for_audit(audit_id)
    findings: list[ClaimFinding] = []
    counts: dict[VerdictStatus, int] = {status: 0 for status in VerdictStatus}

    for claim in claims:
        result = repo.get_verification_by_claim(claim.id)
        if result is None:
            continue
        verification, calculation, evidences = result
        counts[verification.verdict] += 1
        findings.append(
            ClaimFinding(
                claim=claim,
                verification=verification,
                calculation=calculation,
                evidences=evidences,
            )
        )

    summary = AuditSummary(
        total_claims=len(findings),
        supported=counts[VerdictStatus.SUPPORTED],
        contradicted=counts[VerdictStatus.CONTRADICTED],
        insufficient_evidence=counts[VerdictStatus.INSUFFICIENT_EVIDENCE],
        ambiguous=counts[VerdictStatus.AMBIGUOUS],
        not_verifiable=counts[VerdictStatus.NOT_VERIFIABLE],
    )
    return AuditReport(audit_id=audit_id, company=company, summary=summary, findings=findings)


def export_report_json(report: AuditReport) -> str:
    """Serialize canonical AuditReport to formatted JSON."""
    return report.model_dump_json(indent=2)


def export_report_html(report: AuditReport) -> str:
    """Render a self-contained, XSS-safe HTML investigative report from AuditReport."""
    cards: list[str] = []
    for f in report.findings:
        verdict = f.verification.verdict.value
        badge_color = {
            "SUPPORTED": "#15803d",
            "CONTRADICTED": "#b91c1c",
            "INSUFFICIENT_EVIDENCE": "#a16207",
            "AMBIGUOUS": "#7e22ce",
            "NOT_VERIFIABLE": "#475569",
        }.get(verdict, "#334155")

        calc_html = ""
        if f.calculation is not None:
            inputs_str = ", ".join(
                f"{escape_html(k)}={escape_html(str(v))}"
                for k, v in f.calculation.input_values.items()
            )
            calc_html = (
                f"<p><strong>Calculation:</strong> "
                f"<code>{escape_html(f.calculation.operation)}({inputs_str}) = "
                f"{escape_html(str(f.calculation.output_value))} "
                f"{escape_html(f.calculation.unit)}</code></p>"
            )

        ev_items = "".join(
            f"<li><strong>Page {ev.page_number or 'N/A'}</strong> "
            f"[{escape_html(ev.retrieval_channel)}]: "
            f"<code>{escape_html(ev.content[:300])}</code></li>"
            for ev in f.evidences
        )
        cards.append(
            f"<section class='card'>"
            f"<div class='card-head'>"
            f"<span class='badge' style='background:{badge_color}'>{escape_html(verdict)}</span>"
            f"<span>{escape_html(f.claim.speaker or 'Unknown Speaker')} "
            f"({escape_html(f.claim.source_span)})</span>"
            f"</div>"
            f"<h3>{escape_html(f.claim.atomic_statement)}</h3>"
            f"<p><strong>Metric / Period:</strong> {escape_html(f.claim.metric or 'N/A')} | "
            f"{escape_html(f.claim.fiscal_period or 'N/A')} "
            f"(vs {escape_html(f.claim.comparison_period or 'N/A')})</p>"
            f"{calc_html}"
            f"<p><strong>Explanation:</strong> {escape_html(f.verification.explanation)}</p>"
            f"<ul>{ev_items}</ul>"
            f"</section>"
        )

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>AuditGraph Report - {escape_html(report.company.ticker)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;"
        "background:#f8fafc;color:#0f172a}"
        ".summary{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:1rem 0}"
        ".stat{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:12px}"
        ".card{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:16px;"
        "margin:12px 0}"
        ".card-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}"
        ".badge{color:#fff;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:700}"
        "code{background:#f1f5f9;padding:2px 6px;border-radius:4px}"
        "</style></head><body>"
        f"<h1>AuditGraph Report: {escape_html(report.company.name)} "
        f"({escape_html(report.company.ticker)})</h1>"
        f"<p>Audit ID: <code>{escape_html(str(report.audit_id))}</code> | "
        f"Generated: {escape_html(report.generated_at.isoformat())}</p>"
        "<div class='summary'>"
        f"<div class='stat'><strong>Total Claims:</strong> {report.summary.total_claims}</div>"
        f"<div class='stat'><strong>Supported:</strong> {report.summary.supported}</div>"
        f"<div class='stat'><strong>Contradicted:</strong> {report.summary.contradicted}</div>"
        f"<div class='stat'><strong>Insufficient:</strong> "
        f"{report.summary.insufficient_evidence}</div>"
        f"<div class='stat'><strong>Ambiguous:</strong> {report.summary.ambiguous}</div>"
        f"<div class='stat'><strong>Not Verifiable:</strong> {report.summary.not_verifiable}</div>"
        "</div>"
        + "".join(cards)
        + "</body></html>"
    )
