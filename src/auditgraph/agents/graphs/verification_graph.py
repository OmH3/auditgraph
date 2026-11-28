"""Bounded LangGraph workflow for claim evidence investigation and verification."""

import logging
from typing import Any
from uuid import UUID

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from auditgraph.agents.state.audit_state import AuditAgentState
from auditgraph.agents.tools.verification_tools import (
    calculate_abs_diff_tool,
    calculate_growth_tool,
    calculate_pp_change_tool,
    search_multimodal_evidence,
    validate_metric_compatibility_tool,
)
from auditgraph.core.enums import ClaimType
from auditgraph.core.exceptions import VerificationError
from auditgraph.core.schemas import Calculation, Claim, Evidence, Verification
from auditgraph.evidence.interpretation.interpreter import (
    DeterministicTableEvidenceInterpreter,
    EvidenceInterpreter,
)
from auditgraph.ingestion.loaders.sec_edgar import XbrlFact
from auditgraph.retrieval.text.retriever import QdrantHybridTextRetriever
from auditgraph.retrieval.visual.retriever import QdrantVisualRetriever
from auditgraph.verification.compatibility.checker import CompatibilityContext
from auditgraph.verification.verdicts.classifier import VerificationPolicy, classify_verdict

logger = logging.getLogger("auditgraph.agents.graph")


class ClaimVerificationWorkflow:
    """Bounded, checkpointed LangGraph workflow verifying one Claim at a time."""

    def __init__(
        self,
        text_retriever: QdrantHybridTextRetriever,
        visual_retriever: QdrantVisualRetriever | None = None,
        interpreter: EvidenceInterpreter | None = None,
        xbrl_facts: list[XbrlFact] | None = None,
        policy: VerificationPolicy | None = None,
        max_retries: int = 1,
    ) -> None:
        self._text_retriever = text_retriever
        self._visual_retriever = visual_retriever
        self._interpreter: EvidenceInterpreter = (
            interpreter or DeterministicTableEvidenceInterpreter()
        )
        self._xbrl_facts = xbrl_facts or []
        self._policy = policy or VerificationPolicy()
        self._max_retries = max_retries
        self._checkpointer = MemorySaver()
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(AuditAgentState)
        builder.add_node("plan_evidence", self._plan_evidence)
        builder.add_node("retrieve_evidence", self._retrieve_evidence)
        builder.add_node("interpret_evidence", self._interpret_evidence)
        builder.add_node("reformulate_query", self._reformulate_query)
        builder.add_node("validate_and_calculate", self._validate_and_calculate)
        builder.add_node("finalize_verdict", self._finalize_verdict)

        builder.add_edge(START, "plan_evidence")
        builder.add_conditional_edges(
            "plan_evidence",
            self._route_after_plan,
            {
                "skip_to_verdict": "finalize_verdict",
                "retrieve": "retrieve_evidence",
            },
        )
        builder.add_edge("retrieve_evidence", "interpret_evidence")
        builder.add_conditional_edges(
            "interpret_evidence",
            self._route_after_interpret,
            {
                "calculate": "validate_and_calculate",
                "retry": "reformulate_query",
                "insufficient": "finalize_verdict",
            },
        )
        builder.add_edge("reformulate_query", "retrieve_evidence")
        builder.add_edge("validate_and_calculate", "finalize_verdict")
        builder.add_edge("finalize_verdict", END)

        return builder.compile(checkpointer=self._checkpointer)

    def run(self, claim: Claim, company_id: UUID) -> AuditAgentState:
        """Execute the bounded verification graph for a single claim."""
        initial_state: AuditAgentState = {
            "audit_id": claim.audit_id,
            "company_id": str(company_id),
            "claim": claim,
            "search_queries": [],
            "attempt": 0,
            "max_retries": self._max_retries,
            "evidence": [],
            "interpreted_figures": None,
            "compatibility": None,
            "calculation": None,
            "verification": None,
            "trace_log": [],
        }
        config: Any = {"configurable": {"thread_id": f"{claim.audit_id}:{claim.id}"}}
        result: AuditAgentState = self._graph.invoke(initial_state, config=config)
        return result

    def _plan_evidence(self, state: AuditAgentState) -> dict[str, Any]:
        claim = state["claim"]
        trace = list(state.get("trace_log", []))
        if claim.claim_type == ClaimType.QUALITATIVE:
            trace.append("plan_evidence: qualitative claim skipped retrieval")
            return {"search_queries": [], "trace_log": trace}

        parts = [
            (claim.metric or "").replace("_", " "),
            claim.fiscal_period or "",
            claim.comparison_period or "",
        ]
        primary_query = " ".join(p for p in parts if p).strip() or claim.atomic_statement
        trace.append(f"plan_evidence: query='{primary_query}'")
        return {"search_queries": [primary_query], "trace_log": trace}

    @staticmethod
    def _route_after_plan(state: AuditAgentState) -> str:
        if state["claim"].claim_type == ClaimType.QUALITATIVE:
            return "skip_to_verdict"
        return "retrieve"

    def _retrieve_evidence(self, state: AuditAgentState) -> dict[str, Any]:
        queries = state.get("search_queries", [])
        query = queries[-1] if queries else state["claim"].atomic_statement
        company_uuid = UUID(state["company_id"])
        hits = search_multimodal_evidence(
            query=query,
            text_retriever=self._text_retriever,
            visual_retriever=self._visual_retriever,
            company_id=company_uuid,
            limit=5,
        )
        trace = list(state.get("trace_log", []))
        trace.append(f"retrieve_evidence(attempt={state.get('attempt', 0)}): {len(hits)} hits")
        return {"evidence": hits, "trace_log": trace}

    def _interpret_evidence(self, state: AuditAgentState) -> dict[str, Any]:
        claim = state["claim"]
        evidences = state.get("evidence", [])
        figures = self._interpreter.interpret(claim, evidences, self._xbrl_facts)
        trace = list(state.get("trace_log", []))
        trace.append(
            "interpret_evidence: extracted figures"
            if figures is not None
            else "interpret_evidence: no figures extracted"
        )
        return {"interpreted_figures": figures, "trace_log": trace}

    @staticmethod
    def _route_after_interpret(state: AuditAgentState) -> str:
        if state.get("interpreted_figures") is not None:
            return "calculate"
        if state.get("attempt", 0) < state.get("max_retries", 1):
            return "retry"
        return "insufficient"

    @staticmethod
    def _reformulate_query(state: AuditAgentState) -> dict[str, Any]:
        claim = state["claim"]
        attempt = state.get("attempt", 0) + 1
        queries = list(state.get("search_queries", []))
        fallback = f"{claim.atomic_statement} financial statement table"
        queries.append(fallback)
        trace = list(state.get("trace_log", []))
        trace.append(f"reformulate_query(attempt={attempt}): '{fallback}'")
        return {"attempt": attempt, "search_queries": queries, "trace_log": trace}

    @staticmethod
    def _validate_and_calculate(state: AuditAgentState) -> dict[str, Any]:
        claim = state["claim"]
        figures = state["interpreted_figures"]
        trace = list(state.get("trace_log", []))
        if figures is None:
            return {"trace_log": trace}

        claim_ctx = CompatibilityContext(
            company_id=state["company_id"],
            metric=claim.metric,
            fiscal_period=claim.fiscal_period,
            comparison_period=claim.comparison_period,
            basis=claim.basis,
        )
        evidence_ctx = CompatibilityContext(
            company_id=state["company_id"],
            metric=figures.metric,
            fiscal_period=figures.current_period,
            comparison_period=figures.prior_period,
            basis=figures.basis,
            currency=figures.currency,
        )
        compatibility = validate_metric_compatibility_tool(claim_ctx, evidence_ctx)

        calculation: Calculation | None = None
        if (
            compatibility.is_compatible
            and figures.prior_value is not None
            and figures.current_value is not None
        ):
            try:
                if claim.expected_unit == "percentage_points" or figures.unit == "percent":
                    calculation = calculate_pp_change_tool(
                        figures.prior_value, figures.current_value, figures.evidence_ids
                    )
                elif claim.expected_unit == "percent" or claim.reported_value is None:
                    calculation = calculate_growth_tool(
                        figures.prior_value, figures.current_value, figures.evidence_ids
                    )
                else:
                    calculation = calculate_abs_diff_tool(
                        figures.prior_value,
                        figures.current_value,
                        figures.evidence_ids,
                        unit=figures.unit,
                    )
            except VerificationError as exc:
                trace.append(f"validate_and_calculate: calculation error ({exc})")

        trace.append(
            f"validate_and_calculate: compatible={compatibility.is_compatible}, "
            f"calc={calculation.output_value if calculation else None}"
        )
        return {
            "compatibility": compatibility,
            "calculation": calculation,
            "trace_log": trace,
        }

    def _finalize_verdict(self, state: AuditAgentState) -> dict[str, Any]:
        claim = state["claim"]
        evidences: list[Evidence] = state.get("evidence", [])
        figures = state.get("interpreted_figures")
        evidence_ids = figures.evidence_ids if figures else [ev.id for ev in evidences]
        verification: Verification = classify_verdict(
            claim=claim,
            evidence_ids=evidence_ids,
            calculation=state.get("calculation"),
            compatibility=state.get("compatibility"),
            policy=self._policy,
        )
        trace = list(state.get("trace_log", []))
        trace.append(f"finalize_verdict: {verification.verdict}")
        return {"verification": verification, "trace_log": trace}
