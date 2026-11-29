"""M1 evaluation harness: ingest an episode, ask, judge, report.

No network happens in here on its own. `llm.ChatClient` is the only place
that can reach an API, and `run --dry-run` never constructs one.
"""
