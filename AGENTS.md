# Repository Guidelines

## Project Structure & Module Organization

- `src/cgraph/`: extraction, validation, concept linking; `ner_v2/` and `entity_typing_v2/`: research workflows.
- `scripts/`: runners, audits, Neo4j importers; `tests/`: pytest suites.
- `config/`: settings; `contracts/`: schemas, ontologies, partitions, provenance locks.
- `docs/architecture/`: KG design; `reports/`: metrics and evidence.
- `data/`, `artifacts/`: Git-excluded inputs, labels, weights, predictions.

## Build, Test, and Development Commands

Python 3.11; repository root:

- `uv sync --frozen --extra test`: install locked dependencies.
- `uv run --no-sync cgraph fetch-dev`: fetch permitted DEV data.
- `uv run --no-sync cgraph download-models`: download pinned assets.
- `uv run --no-sync cgraph train`: train baseline classifier.
- `uv run --no-sync cgraph extract --subset validation --output artifacts/new_run`: extract predictions.
- `uv run --no-sync python -m pytest tests/test_semantic_concepts.py -q`: focused tests.

Workflow extras (see `docs/`): `ner-v2`, `research`, `relex`.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` functions/modules, `PascalCase` classes, `UPPER_SNAKE_CASE` constants, and descriptive stage identifiers. Preserve UTF-8 and exact evidence offsets. Follow nearby style; no formatter/linter is configured.

Write code comments in Russian.

## Testing Guidelines

**Refresh Graphify after each task that changes this repository.** After verification, run `graphify update .` from the repository root if `graphify-out/graph.json` exists. Keep existing corpus exclusions and report a missing index or a failed update.

Use `test_*.py` files and `test_*` functions. Cover contracts, split isolation, evidence integrity, and algorithm boundaries. Separate synthetic fixtures from corpus metrics. Some tests require data/models; no coverage threshold.

## Commit & Pull Request Guidelines

Follow recent `feat:`/`research:` subjects, including stages. PRs should describe changes, affected stages, validation/results, prerequisites, limitations, and linked issues/reports.

## Research Integrity & Configuration

Preserve frozen contracts/completed runs; use new output directories. Keep Gold labels outside inference and train/validation separate. Record seeds, thresholds, revisions, hashes, provenance. Keep credentials in untracked `.env`; exclude weights.

## AI Agent Instructions

- **Strict scope:** perform only explicitly requested work; avoid unnecessary refactoring, optimization, experiments, or architecture changes.
- Stage 2G.3 Knowledge Graph is complete. Changing existing Neo4j namespaces, data, thresholds, embeddings, or factual relations requires explicit permission.
- Distinguish factual `RELEX_REL`, conceptual `HAS_SHARED_CONCEPT`, and semantic `SIMILAR_TO`. Never infer factual dependencies from similarity. Preserve provenance.
- Use one heavy model worker by default. Allow at most two heavy workers total when justified and authorized, counting all active research runs.
- Before lengthy operations, display a clear UPPERCASE warning. Use real `tqdm` for lengthy batch processing.
- Check Git branch/status before editing. Never run `reset --hard` or delete existing artifacts without explicit permission.
- Commit and push every completed task-related change, including documentation and configuration edits, after necessary checks and without further confirmation, unless the user explicitly prohibits committing or pushing for that task. Do not leave completed changes uncommitted or unpushed. Use the current branch, exclude unrelated changes, and never force-push.
- Before committing or pushing, verify the current branch and staged diff. Stage only task-related files and exclude secrets.
- Reuse existing components and minimal dependencies; justify additional frameworks/abstractions.
- Run only necessary tests for affected components; avoid the full heavy pipeline for small changes.

## Single-Agent Development

- The main agent performs all analysis, planning, implementation, testing, review, and documentation. Creating or using subagents is forbidden. Perform code review within the same agent process.
- Break complex tasks into sequential stages. Minimize token and context use.
- Use Graphify for targeted navigation and reuse completed reads, existing components, and tests. Avoid optional refactoring.

## Review

- Personally inspect changes against the project contracts, artifacts, and actual test results.
- Check edge cases, error handling, data integrity, metric definitions, provenance, and integration.
- Add regression tests for confirmed defects, rerun affected checks, and publish after verification.
