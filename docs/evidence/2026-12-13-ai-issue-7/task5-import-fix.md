# Task5 cold-import regression fix

Base: `9cc459e`. During Task5 verification, a fresh-process import of the Gemini factory failed with ImportError (circular initialization). Existing in-process suites imported Agent modules first and did not expose this ordering.

RED: `uv run pytest tests/structure/test_llm_imports.py -q --tb=short` exited1. The cycle was factory → Gemini client → Agent package → eager service export → partially initialized factory. The fix lazily resolves the two service exports via module __getattr__; public names/__all__ and other exports remain compatible.

GREEN: five fresh Python subprocesses import factory, bridges, contracts, Gemini client or main first, then access public Agent exports, create a lazy session, and call /health. Google Client construction is replaced with a forbidden sentinel and warmup is disabled. All5 import orders pass. Combined with opt-in safeguard tests, the command `uv run pytest tests/providers/llm/test_cloud_guard.py tests/structure/test_llm_imports.py -q --tb=short` produced10pass, exit0.

The final combined candidate also passed751 offline tests with39 skips. This full count includes the separate Task5 smoke/guard work; it is not a count for this isolated fix alone. No Google call, schema, embedding or legacy adapter behavior was changed by the fix. Fresh-context reviewer `review_ai7_task5_final` independently approved the isolated import-fix scope for local commit and verified the broader guarded/import/service set:45 passed,2 cloud skipped with RUN_CLOUD_TESTS=0. No cloud acceptance was approved. No push/PR.
