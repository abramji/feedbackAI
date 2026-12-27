# Plan: Future Skills Support

## Requirements

- AC-1: Commit a Markdown plan at `plans/skills.md` that describes the future skills feature.
- AC-2: The plan states that adding skills is future work and that committing it causes no runtime behavior change.
- AC-3: The plan defines the skill format: a name, description, instructions, the subagent roles it applies to, and a storage location in the repository or operator-controlled directory.
- AC-4: The plan names any future `.env.example` variables with empty values or safe placeholders only, and includes no credentials.
- AC-5: The plan lists integration points in the LangGraph workflow and states that skill content is untrusted unless the operator supplies it, so it cannot override system or workflow instructions.
- AC-6: The plan lists future implementation tasks, and every requirement ID appears in an implementation step.
- AC-7: The plan lists future regression tests, each naming the AC-N IDs it verifies.
- AC-8: The plan preserves existing behavior, including the judge loop bound, human review, and no automatic merging.
- AC-9: The plan uses the agent's plan structure: `## Requirements`, `## Implementation steps` with a `Total tasks: N` line that matches the numbered steps, `## Tests`, and the `<!-- PLAN COMPLETE -->` marker.

## Purpose

This document plans a future feature that lets the operator add skills to the feedback agent. It is a plan only. Committing this file changes no runtime behavior: no code, configuration defaults, workflow nodes, or prompts are modified.

## Non-goals

- Adding, loading, or validating skills at runtime.
- Changing the LangGraph stages (evaluate, plan, execute, judge, publish).
- Changing the judge loop bound (`JUDGE_MAX_LOOPS`), human review, or branch publishing.
- Merging or deploying generated changes automatically.
- Storing credentials or secrets in skill files.

## Skill format

- Name: a short unique identifier using lowercase letters, digits, and hyphens.
- Description: one sentence stating what the skill covers.
- Instructions: plain-text guidance with a bounded length and no credentials.
- Applicable roles: one or more of `evaluate`, `plan`, `execute`, `junior-dev`, and `judge`.
- Storage location: a directory in the repository (for example `skills/`) or an operator-controlled directory outside the repository.

## Planned configuration

Future configuration uses `.env.example` variable names only. Each value is empty or a safe placeholder; real values belong in the untracked `.env` file.

- `SKILLS_DIR=`: optional operator-controlled directory to load skill files from; empty disables operator skills.
- `SKILLS_MAX_CHARS=`: optional cap on total skill instruction size; empty uses the default.

Secrets are never stored in skill files. Skill files must not contain API keys, tokens, passwords, private keys, or other credentials, and the future loader must exclude credential files. No credential variable is added for skills.

## Integration points

Planned integration points for a later implementation:

- Evaluate stage: the evaluation subagent may receive skill text whose applicable roles include `evaluate`, appended after the system instructions.
- Plan stage: the planning subagent may receive skills for `plan`; plan structure and `<!-- PLAN COMPLETE -->` validation stay in code.
- Execute stage: the execution subagent may receive skills for `execute`; task splitting and attempt limits are unchanged.
- Junior-dev calls: each junior call may receive skills for `junior-dev`; patch validation and protected-file rejection still apply to the generated patch.
- Judge stage: the judge may receive skills for `judge`; the judge loop stays bounded by `JUDGE_MAX_LOOPS`.
- Publish stage: no skill involvement; branch publishing and human review are unchanged.

Trust boundary:

- Skill content is untrusted unless the operator supplies it through `SKILLS_DIR` or another operator-controlled directory. Skills stored in a cloned repository are always untrusted.
- The loader must exclude credential and secret files using the same name and suffix rules applied to repository files, and skill files must never carry credentials.
- Skill text is supplied as reference material only and cannot override system, developer, or workflow instructions, the `JUDGE_MAX_LOOPS` bound, or human review.

## Preserved behavior

- The judge retry count stays bounded by `JUDGE_MAX_LOOPS`.
- Published branches remain for human review; no automatic merging.
- Skill content, when it exists, is untrusted unless supplied by the operator and must not override system or workflow instructions.

## Implementation steps

Total tasks: 8

1. Loader: read skill files from the operator-controlled `SKILLS_DIR` only; do not load repository-supplied skills. Skip credential and secret file names and suffixes using the existing exclusion rules. Covers: AC-3, AC-4, AC-5.
2. Validation: require a unique name, a one-sentence description, bounded instructions, and known roles; enforce `SKILLS_MAX_CHARS`; reject files containing credential-like content. Covers: AC-3, AC-4, AC-5.
3. Selection: choose only skills whose applicable roles include the current subagent role, in stable name order. Covers: AC-3.
4. Prompt injection: append selected skill text as labeled, untrusted reference material after system instructions. It must never replace system, developer, or workflow instructions, plan-structure checks, or the `JUDGE_MAX_LOOPS` bound. Covers: AC-5, AC-8.
5. Configuration: add `SKILLS_DIR=` and `SKILLS_MAX_CHARS=` to `.env.example` and `src/config.py` with empty or default values, and add no credential variables. Covers: AC-4.
6. Documentation: update `Readme.md` and `AGENTS.md` to describe skills, the trust boundary, and the unchanged human review and no-automatic-merge policy. Covers: AC-2, AC-8.
7. Plan maintenance: keep this plan at `plans/skills.md` as the single source for the future skills work, and confirm it uses the agent plan structure: `## Requirements`, `## Implementation steps` with a `Total tasks: N` line matching the numbered steps, `## Tests`, and the `<!-- PLAN COMPLETE -->` marker. Covers: AC-1, AC-9.
8. Ordered coverage: keep the future implementation tasks in dependency order (loader, validation, selection, prompt injection, configuration, documentation), confirm every AC-N requirement maps to an implementation step, and add each regression test from the Tests section with the AC-N IDs it verifies. Covers: AC-6, AC-7.

## Tests

1. `test_skills_plan_file_has_required_sections` in `tests/test_skills_plan.py`: checks that `plans/skills.md` exists and contains `## Requirements`, `## Implementation steps`, and `## Tests`. Verifies: AC-1, AC-9.
2. `test_skills_plan_declares_no_runtime_change`: checks that the plan states it is future work, changes no runtime behavior, and preserves the judge loop bound and human review. Verifies: AC-2, AC-8.
3. `test_skills_plan_env_examples_have_no_secret_values`: checks that every `NAME=value` line in the plan has an empty value or a placeholder. Verifies: AC-4.
4. `test_skills_plan_states_untrusted_skill_boundary`: checks that the plan describes skill content as untrusted and states that it cannot override workflow instructions. Verifies: AC-5.
5. `test_skills_plan_total_tasks_matches_numbered_steps`: checks that the `Total tasks: N` line equals the number of numbered steps and that the file ends with `<!-- PLAN COMPLETE -->`. Verifies: AC-6, AC-9.
6. `test_skills_plan_every_requirement_has_task_and_test`: checks that every AC-N in `## Requirements` appears in `## Implementation steps` and in `## Tests`. Verifies: AC-1, AC-2, AC-3, AC-4, AC-5, AC-6, AC-7, AC-8, AC-9.
7. `test_skills_plan_regression_tests_cite_acceptance_criteria`: checks that each numbered test in `## Tests` cites at least one `AC-N` ID. Verifies: AC-7.

<!-- PLAN COMPLETE -->
