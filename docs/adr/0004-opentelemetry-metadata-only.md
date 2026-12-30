# ADR-0004: OpenTelemetry traces, metadata only, on-premise

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

When a run abstains or takes 20 seconds, we need to see which agent did what. The questions and
documents may hold personal data, and the system promises that nothing leaves the server.

## Options

- **LangSmith.** The least work with LangGraph. Hosted by default, and it records full prompts.
- **OpenTelemetry + Langfuse.** Open source, but self-hosting takes several containers.
- **OpenTelemetry + Phoenix.** Open standard, one container, made for LLM traces.

## Decision

OpenTelemetry in the code, Phoenix as the local viewer. Only `tracing.py` imports OpenTelemetry, so
changing the viewer means changing one URL. Tracing is off by default.

- **Metadata only.** An allow-list drops every other attribute. Exception messages are not recorded.
- **The question becomes an HMAC.** A plain hash could be reversed by trying likely questions.
- **The collector must be private.** The host has to resolve to loopback or private addresses, and
  proxies and redirects are disabled.
- **Tracing never breaks a query.** With bad settings it logs an error and stays off.

## What a trace shows

Local run on the sample documents, `qwen2.5:1.5b` on CPU:

    invoke_agent supervisor      23.35s  research > verify > finish
      invoke_agent researcher    17.62s  distance 0.222 (limit 0.30), 4 fragments
        chat qwen2.5:1.5b        17.56s  1096 tokens in, 106 out
      invoke_agent verifier       5.73s  approved
        chat qwen2.5:1.5b         5.72s  468 tokens in, 2 out

    invoke_agent supervisor       0.91s  research > abstain (no_relevant_evidence)
      invoke_agent researcher     0.91s  distance 0.418 (limit 0.30)

Nearly all the time goes to the model, and an off-topic question never reaches it.

## Consequences

- Reading a trace does not show the text. Reproducing a bad answer needs the question from the
  audit log.
- Document names are recorded as they are. A sensitive file name would be visible in the viewer.
- The address is checked once, at start. A DNS change after that is not detected.
- Only the agent run is traced. The original single-pass pipeline is not instrumented yet.
