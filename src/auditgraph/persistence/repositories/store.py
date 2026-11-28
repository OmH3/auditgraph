"""Repository layer for persisting and querying AuditGraph entities."""

import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from auditgraph.core.enums import AuditRunStatus, DocumentType, ProcessingStatus
from auditgraph.core.schemas import (
    AuditRun,
    Calculation,
    Claim,
    Company,
    Document,
    Evidence,
    Verification,
)
from auditgraph.persistence.models.db_models import (
    AuditRunRow,
    Base,
    CalculationRow,
    ClaimRow,
    CompanyRow,
    DocumentRow,
    EvidenceRow,
    HumanReviewRow,
    VerificationRow,
)


class HumanReviewRecord(BaseModel):
    """Structured human review decision for a claim verdict."""

    id: UUID
    audit_id: UUID
    claim_id: UUID
    reviewer: str
    decision: str
    notes: str
    reviewed_at: datetime


class AuditRepository:
    """Thread-safe repository backed by SQLAlchemy (SQLite or PostgreSQL)."""

    def __init__(self, database_url: str = "sqlite+pysqlite:///:memory:") -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self._engine: Engine = create_engine(database_url, connect_args=connect_args)
        Base.metadata.create_all(self._engine)
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)

    def upsert_company(self, company: Company) -> Company:
        with self._session_factory() as session:
            existing = session.scalar(select(CompanyRow).where(CompanyRow.cik == company.cik))
            if existing:
                return Company(
                    id=UUID(existing.id),
                    name=existing.name,
                    ticker=existing.ticker,
                    cik=existing.cik,
                )
            session.add(
                CompanyRow(
                    id=str(company.id),
                    name=company.name,
                    ticker=company.ticker,
                    cik=company.cik,
                )
            )
            session.commit()
            return company

    def get_company(self, company_id: UUID) -> Company | None:
        with self._session_factory() as session:
            row = session.get(CompanyRow, str(company_id))
            if row is None:
                return None
            return Company(id=UUID(row.id), name=row.name, ticker=row.ticker, cik=row.cik)

    def save_document(self, doc: Document, local_path: str | None = None) -> Document:
        with self._session_factory() as session:
            session.merge(
                DocumentRow(
                    id=str(doc.id),
                    company_id=str(doc.company_id),
                    document_type=str(doc.document_type),
                    source_url=doc.source_url,
                    original_filename=doc.original_filename,
                    checksum=doc.checksum,
                    reporting_period=doc.reporting_period,
                    processing_status=str(doc.processing_status),
                    local_path=local_path,
                    created_at=doc.created_at,
                )
            )
            session.commit()
        return doc

    def get_document(self, document_id: UUID) -> tuple[Document, str | None] | None:
        with self._session_factory() as session:
            row = session.get(DocumentRow, str(document_id))
            if row is None:
                return None
            doc = Document(
                id=UUID(row.id),
                company_id=UUID(row.company_id),
                document_type=DocumentType(row.document_type),
                source_url=row.source_url,
                original_filename=row.original_filename,
                checksum=row.checksum,
                reporting_period=row.reporting_period,
                processing_status=ProcessingStatus(row.processing_status),
                created_at=row.created_at,
            )
            return doc, row.local_path

    def create_audit_run(self, audit_run: AuditRun) -> AuditRun:
        with self._session_factory() as session:
            session.add(
                AuditRunRow(
                    id=str(audit_run.id),
                    company_id=str(audit_run.company_id),
                    status=str(audit_run.status),
                    source_document_ids_json=json.dumps(
                        [str(d) for d in audit_run.source_document_ids]
                    ),
                    created_at=audit_run.created_at,
                    completed_at=audit_run.completed_at,
                    failure_details=audit_run.failure_details,
                )
            )
            session.commit()
        return audit_run

    def update_audit_status(
        self,
        audit_id: UUID,
        status: AuditRunStatus,
        failure_details: str | None = None,
    ) -> None:
        with self._session_factory() as session:
            row = session.get(AuditRunRow, str(audit_id))
            if row is None:
                return
            row.status = str(status)
            row.failure_details = failure_details
            if status in {
                AuditRunStatus.COMPLETED,
                AuditRunStatus.PARTIAL_COMPLETION,
                AuditRunStatus.FAILED,
            }:
                row.completed_at = datetime.now(UTC)
            session.commit()

    def get_audit_run(self, audit_id: UUID) -> AuditRun | None:
        with self._session_factory() as session:
            row = session.get(AuditRunRow, str(audit_id))
            if row is None:
                return None
            doc_ids = [UUID(x) for x in json.loads(row.source_document_ids_json)]
            return AuditRun(
                id=UUID(row.id),
                company_id=UUID(row.company_id),
                status=AuditRunStatus(row.status),
                source_document_ids=doc_ids,
                created_at=row.created_at,
                completed_at=row.completed_at,
                failure_details=row.failure_details,
            )

    def save_claim_result(
        self,
        audit_id: UUID,
        claim: Claim,
        evidences: list[Evidence],
        calculation: Calculation | None,
        verification: Verification,
    ) -> None:
        with self._session_factory() as session:
            session.merge(
                ClaimRow(
                    id=str(claim.id),
                    audit_id=str(audit_id),
                    payload_json=claim.model_dump_json(),
                )
            )
            for ev in evidences:
                session.merge(
                    EvidenceRow(
                        id=str(ev.id),
                        audit_id=str(audit_id),
                        source_document_id=str(ev.source_document_id),
                        page_number=ev.page_number,
                        payload_json=ev.model_dump_json(),
                    )
                )
            if calculation is not None:
                session.merge(
                    CalculationRow(
                        id=str(calculation.id),
                        audit_id=str(audit_id),
                        payload_json=calculation.model_dump_json(),
                    )
                )
            session.merge(
                VerificationRow(
                    id=str(verification.id),
                    audit_id=str(audit_id),
                    claim_id=str(claim.id),
                    payload_json=verification.model_dump_json(),
                )
            )
            session.commit()

    def get_claims_for_audit(self, audit_id: UUID) -> list[Claim]:
        with self._session_factory() as session:
            rows = session.scalars(select(ClaimRow).where(ClaimRow.audit_id == str(audit_id))).all()
            return [Claim.model_validate_json(r.payload_json) for r in rows]

    def get_verifications_for_audit(self, audit_id: UUID) -> list[Verification]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(VerificationRow).where(VerificationRow.audit_id == str(audit_id))
            ).all()
            return [Verification.model_validate_json(r.payload_json) for r in rows]

    def get_verification_by_claim(
        self, claim_id: UUID
    ) -> tuple[Verification, Calculation | None, list[Evidence]] | None:
        with self._session_factory() as session:
            v_row = session.scalar(
                select(VerificationRow).where(VerificationRow.claim_id == str(claim_id))
            )
            if v_row is None:
                return None
            verification = Verification.model_validate_json(v_row.payload_json)
            calc: Calculation | None = None
            if verification.calculation_id is not None:
                c_row = session.get(CalculationRow, str(verification.calculation_id))
                if c_row is not None:
                    calc = Calculation.model_validate_json(c_row.payload_json)
            evidences = self._load_evidences(session, verification.evidence_ids)
            return verification, calc, evidences

    def get_evidence(self, evidence_id: UUID) -> Evidence | None:
        with self._session_factory() as session:
            row = session.get(EvidenceRow, str(evidence_id))
            if row is None:
                return None
            return Evidence.model_validate_json(row.payload_json)

    def save_human_review(
        self,
        audit_id: UUID,
        claim_id: UUID,
        reviewer: str,
        decision: str,
        notes: str,
    ) -> HumanReviewRecord:
        record = HumanReviewRecord(
            id=uuid4(),
            audit_id=audit_id,
            claim_id=claim_id,
            reviewer=reviewer,
            decision=decision,
            notes=notes,
            reviewed_at=datetime.now(UTC),
        )
        with self._session_factory() as session:
            session.add(
                HumanReviewRow(
                    id=str(record.id),
                    audit_id=str(audit_id),
                    claim_id=str(claim_id),
                    reviewer=reviewer,
                    decision=decision,
                    notes=notes,
                    reviewed_at=record.reviewed_at,
                )
            )
            session.commit()
        return record

    @staticmethod
    def _load_evidences(session: Session, evidence_ids: list[UUID]) -> list[Evidence]:
        out: list[Evidence] = []
        for eid in evidence_ids:
            row = session.get(EvidenceRow, str(eid))
            if row is not None:
                out.append(Evidence.model_validate_json(row.payload_json))
        return out
