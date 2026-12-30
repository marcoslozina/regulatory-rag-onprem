"""The two agents, built on the existing RAG pipeline."""
from __future__ import annotations

import re

import backends
import generation
import groundingguard
import rag
import tracing
from agents.domain import Evidence, Finding, Verdict
from ragconfig import LLM_MODEL, LLM_SEED, MAX_DISTANCE, TENANT, TOP_K, is_refusal
from retrieval import RetrievedChunk

_VERIFIER_SYSTEM = (
    "Sos un verificador estricto de respuestas sobre normativa. Te doy un CONTEXTO, una "
    "PREGUNTA y una RESPUESTA. Decidís si TODO lo que afirma la respuesta está "
    "EXPLÍCITAMENTE respaldado por el contexto. Si algún dato no está, respondé NO. "
    "Respondé UNA sola palabra: SI o NO."
)


_PERIODS = {
    "día": re.compile(r"\b(d[ií]as?|diari[oa]s?|diariamente)\b", re.IGNORECASE),
    "semana": re.compile(r"\b(semanas?|semanal(es|mente)?)\b", re.IGNORECASE),
    "mes": re.compile(r"\b(mes(es)?|mensual(es|mente)?)\b", re.IGNORECASE),
    "año": re.compile(r"\b(años?|anual(es|mente)?)\b", re.IGNORECASE),
}


def unsupported_periods(draft: str, context: str) -> list[str]:
    """Periods the draft mentions and the evidence never does. The local model approved "two
    days a month" when the rule said "a week", so this is checked in code (ADR-0005)."""
    return [name for name, pattern in _PERIODS.items()
            if pattern.search(draft) and not pattern.search(context)]


def named_versions(question: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """When the question names years that appear in file names, keep only those files. The model
    credited the 2023 rules with a benefit that only the 2024 version has (ADR-0005)."""
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
    matching = [c for c in chunks if any(year in c.source for year in years)]
    return matching or chunks


class RagResearcher:
    """Searches the tenant's documents and drafts a cited answer."""

    def __init__(self, tenant: str = TENANT, top_k: int = TOP_K,
                 max_distance: float = MAX_DISTANCE) -> None:
        self._tenant = tenant
        self._top_k = top_k
        self._max_distance = max_distance

    def research(self, question: str, attempt: int, feedback: str) -> Finding:
        # A retry reads more fragments and is told why the last draft was rejected. With
        # temperature 0, repeating the same input would only repeat the same draft.
        gate = rag._retrieve_and_gate(
            question, self._top_k * attempt, self._max_distance, self._tenant, None)
        tracing.current().set({"rag.gate.decision": gate.reason,
                               "rag.gate.distance": gate.best_distance,
                               "rag.gate.threshold": self._max_distance})
        if gate.reason != "ok" or not gate.chunks:
            return Finding(evidence=(), draft=None)
        chunks = named_versions(question, gate.chunks)
        evidence = tuple(Evidence(c.text, c.source, c.page) for c in chunks)
        system = generation.SYSTEM_PROMPT
        if feedback:
            system += f"\n\nUn verificador rechazó tu respuesta anterior: {feedback}. Corregila."
        text = generation.generate_answer(question, chunks, system=system)
        return Finding(evidence=evidence, draft=None if is_refusal(text) else text)


class GroundingVerifier:
    """Cheap deterministic checks first, then a yes/no question to the model.

    Fail-closed: anything other than a clear yes rejects the draft."""

    def verify(self, question: str, finding: Finding) -> Verdict:
        draft = finding.draft or ""
        chunks = [RetrievedChunk(e.text, e.source, e.page, 0.0) for e in finding.evidence]
        grounding = groundingguard.check_answer(draft, chunks, question)
        context = "\n\n".join(e.text for e in finding.evidence)
        unsupported = unsupported_periods(draft, context)
        if not grounding.grounded:
            unsupported += map(str, [*grounding.ungrounded_numbers, *grounding.ungrounded_entities])
        if unsupported:
            return Verdict(False, "datos sin respaldo: " + ", ".join(unsupported))
        reply = backends.chat(
            _VERIFIER_SYSTEM,
            f"CONTEXTO:\n{context}\n\nPREGUNTA: {question}\n\nRESPUESTA: {draft}\n\n"
            "¿El contexto respalda TODO lo afirmado? (SI/NO)",
            model=LLM_MODEL, temperature=0, seed=LLM_SEED,
        )
        words = reply.strip().upper().replace("Í", "I").split()
        if words and words[0].strip(".,;:*") == "SI":
            return Verdict(True)
        return Verdict(False, "el contexto no respalda todo lo afirmado")
