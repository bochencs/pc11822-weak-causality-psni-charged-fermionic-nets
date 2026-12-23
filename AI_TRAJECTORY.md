# AI Trajectory Overview (PC-11822)

- **Models used**: `GPT-6 series (xhigh) and Gemini series`
- **Trace file**: [`trace/ai_trajectory.jsonl`](trace/ai_trajectory.jsonl)
- **Event count**: 270 chronological events across 5 UTC sessions (`2026-12-20T04:46:55.961Z` to `2026-12-23T05:04:39Z`), comprising 3 derivation reasoning summaries, 6 assistant summaries, 155 tool calls, and 106 tool outputs.
- **Coverage**: Preserves the chronological derivation, LaTeX typesetting, exact Python verification (`check.py`), and two-round independent mathematical audit ([`independent/AUDIT.md`](independent/AUDIT.md), final defects `P0 = 0, P1 = 0`).
- **Sanitization**: Local host paths, internal environment metadata, and unrelated workspace entries have been stripped while preserving all PC-11822 mathematical derivations, audits, and verification outputs.
