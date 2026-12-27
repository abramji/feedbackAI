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

## Implementation steps

Total tasks: 7

1. Create `plans/skills.md` with a title, purpose, and non-goals; state that this is a plan only and that it changes no runtime behavior. Covers: AC-1, AC-2, AC-8.
2. Document the skill format: name, description, instructions, applicable subagent roles (evaluate, plan, execute, junior-dev, judge), and storage location. Covers: AC-3.
3. Document planned configuration as `.env.example` variable names with empty values or safe placeholders, such as a skills directory variable, and state that secrets are never stored in skill files. Covers: AC-4.
4. Document integration points in the LangGraph stages and the trust boundary: skill text is untrusted unless supplied by the operator, is excluded from credential files, and cannot override system or workflow instructions. Covers: AC-5.
5. Add the ordered future implementation tasks for loader, validation, selection, prompt injection, configuration, and documentation, with each task citing the AC-N IDs it covers. Covers: AC-6.
6. Add the future regression test list in the `## Tests` section, with each test citing the AC-N IDs it verifies. Covers: AC-7.
7. Confirm the file uses the agent plan structure: section headings, `Total tasks: N` matching the numbered steps, and the final completion marker. Covers: AC-9.

## Tests

1. `test_skills_plan_file_has_required_sections` in `tests/test_skills_plan.py`: checks that `plans/skills.md` exists and contains `## Requirements`, `## Implementation steps`, and `## Tests`. Verifies: AC-1, AC-9.
2. `test_skills_plan_declares_no_runtime_change`: checks that the plan states it is future work and changes no runtime behavior, and that it preserves the judge loop bound and human review. Verifies: AC-2, AC-8.
3. `test_skills_plan_env_examples_have_no_secret_values`: checks that every `NAME=value` line in the plan has an empty value or a placeholder. Verifies: AC-4.
4. `test_skills_plan_states_untrusted_skill_boundary`: checks that the plan describes skill content as untrusted and states that it cannot override workflow instructions. Verifies: AC-5.
5. `test_skills_plan_total_tasks_matches_numbered_steps`: checks that the `Total tasks: N` line equals the number of numbered steps and that the file ends with `<!-- PLAN COMPLETE -->`. Verifies: AC-6, AC-9.
6. `test_skills_plan_every_requirement_has_task_and_test`: checks that every AC-N in `## Requirements` appears in `## Implementation steps` and in `## Tests`. Verifies: AC-1, AC-2, AC-3, AC-4, AC-5, AC-6, AC-7, AC-8, AC-9.
7. `test_skills_plan_regression_tests_cite_acceptance_criteria`: checks that each numbered test in `## Tests` cites at least one `AC-N` ID. Verifies: AC-7.
