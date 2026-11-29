# WeftMem evals: data layer + harness

Normalizes third-party memory benchmarks (LoCoMo10 first) into our episode format, then runs the harness.

## 系统定义与对照口径（重要）

| 名字 | 是什么 | **不是**什么 |
| --- | --- | --- |
| `weftmem` | 产品里真正的 WeftMem 引擎（写入 turns → 召回 → `render_note` → 回答） | — |
| `naive` | 单轮词法 top-k 检索 + 同一段 prompt，无融合、无事实层 | 不是 PipesHub 的检索栈 |
| `nomem` | 只把问题发给模型，**不注入任何记忆**（= 把 `PIPESHUB_ENABLE_WEFTMEM` 关掉后的行为） | **不是「原始 PipesHub」**：PipesHub 真正的能力是把内容**摄取进知识库**后做多跳检索（官方称 Google FRAMES 92.7%）。我们这条基线没有摄取、没有它的 hybrid/图检索，所以它测的是「**无记忆下限**」，不能当作上游能力 |

如果把 `nomem` 的数字当作「PipesHub 做不出来」，结论是错的：LoCoMo 是对话级记忆题，要先把对话**入库**再问；上游的上限要在**摄取管线**上测。这条基线尚未实现（见 `docs/` 里的 B3' 计划）。

> 评测历史（2026-11-27）：最初的裁判 rubric 把「答案含 gold + 多余解释」判成 partial，导致同一批答案 3 correct 被低报为 6 correct 的一半以下；已改为 3 票多数 + 「多余细节不降级」，并提供 `python -m evals.weftmem.rejudge` 只重判不重答。任何早期数字都应以重判后的为准。

- **Source**: LoCoMo10, `locomo10.json` from https://github.com/snap-research/locomo (`data/locomo10.json`). Put it at `evals/weftmem/data/locomo10.json`. That directory is git-ignored; never commit it.
- **Run** from the repo root (the dir that contains `evals/`), no install needed:
  `python -m evals.weftmem.import_cli --format locomo --path evals/weftmem/data/locomo10.json --out out/episodes.jsonl [--episode-id conv-26] [--limit 3]`
- **Own data**: `--format jsonl --path mine.jsonl --out out/episodes.jsonl`. Each row is an `EvalEpisode` (has `sessions`) or an `EvalQuestion` (has `question_id`), validated and passed through. An optional `"kind": "episode"|"question"` overrides that detection. Bad rows are skipped and counted as warnings.
- **Output**: two files. `--out` holds episodes, one JSON per line. Questions go to `<out stem>.questions.jsonl` (or `--questions-out`). A summary line and warnings (stderr) are printed at the end.
- **Fields**: `EvalTurn{turn_id, session_id, speaker, text, occurred_at, dia_id, image_caption}`; `EvalSession{session_id, occurred_at, turns}`; `EvalEpisode{episode_id, sessions}`; `EvalQuestion{question_id, episode_id, question, answer, category, evidence, evidence_turn_ids, adversarial_answer}`.
- **Evidence**: `evidence` keeps the raw `D1:3` form. `evidence_turn_ids` resolves it to `turn_id`s; `EvalEpisode.dia_to_turn_id()` gives the same map. Hit-rate is computed on these.
- **Ids**: `uuid5(ID_NAMESPACE, f"{episode_id}:{session_id}:{idx}")`, with `idx` the position in the source list. Questions use `qa` as the session part. The namespace is fixed in `schema.py`; the same input always gives the same ids.
- **Times**: LoCoMo dates carry no zone, so all are stamped UTC. Only the order matters.
- **Tests**: from the repo root, `python -m pytest evals/weftmem/tests -q` (needs `pydantic>=2` and `pytest`). Run it from the root so the `evals` package is importable; `backend/` is not involved.
