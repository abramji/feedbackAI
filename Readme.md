The purpose of the repository is to listen on GitHub and identify any issue tied to a repository or an enhacement.
(In order to simplify the process, the agent will be polling Github vs. having a webhook tied to github. The main reason is to have this agent to be run locally vs having it on a cloud provider. As it will run locally, to ensure security, the API will not be exposed on the open)
The first action is to reach Github every hour to find out if new incidents have been created or enhancements have been requested. This action is deterministic and does not require AI.
Once a new item has been identified, it is being shared with the agent, then the agent (high level functional view):
- Evaluate the request to understand if there is any malicius request
- Assign the ticket to ensure it is not being worked again
- Clone the repository
- Analyze the request vs. repository to confirm the action is needed
- If not change is needed, it will update the item to done with the comments that no action was performed as the code already covered it
- if change is needed, it will create a plan, evaluate the code, perform the change and run the regression tests
- If execution is complete but the judge does not approve within the configured review cycles, the agent publishes the changes to an issue branch with a completeness score and summary, then leaves the issue open with `agent:needs-review` for user revision. If execution itself is incomplete, no branch is published.
- The completeness score is the rounded percentage of plan acceptance criteria marked `met` in the final judge evaluation.
- Once approved, the agent pushes the change to GitHub on a new branch tied to the ticket so the user can decide whether to merge or discard it.
- On approval, update the ticket to completed with a link to the committed branch.

Set Up needed:
Include on the .env all the variables needed
- Personal access token for GitHub
- User id tied to the issues to be reviewed
- Personal token for the LLM to be used
- LLM for each one of the subagents
- number of loops review performed by the judge

This agent is built in python, on the requirements.txt you will find all the required python libraries needed.

Detailed steps within the agent
- Deterministic (not tied to an agent)
    - poll from Github every X min/hours based on .env
    - Get issues tied to the user found on .env
    - From the issue, identify the repository
- Agent flow build on langgraph:
    - input: 
        - Issue information
        - Repository name
    - Internal flow
        - Evaluation sub-agent
            - Model identified on .env under eval-subagent
            - Confirm if changes are needed and update the ticket to in progress, if not, update the issue to Duplicated
        - Plan sub-agent
            - Model identified on .env under plan-subagent
            - create a plan for the change and include it as a md on the repository. including Test Cases to evaluate the changes to be added as part of the full regression test suit.
        - Execution sub-agent 
            - Model identified on .env under execution-subagent
            - Based on the plan assigns tasks to the Junior Dev Sub-agent and validates the completion of the plan
        - Junior Dev Sub-agent
            - Model identified on .env under junior-dev
            - Modifies the repository accordingly to the tasks assigned by the execute agent.
        - Judge sub-agent
            - Model identified on .env under judge-subagent
            - review the changes, confirm the test case execution and compare with the original ticket, if requirements are not meet, it sends back the request to the execution sub-agent to a max of x times (x will be defined on the .env files).
    - commit the changes on the repo on a new branch and update the ticket to done

## Running the local agent

- Use Python 3.10 or newer. Create a virtual environment, install the libraries in
  `requirements.txt`, and fill in the commented values in `.env` (see `.env.example`
  for the same template).
- On Windows, a fresh setup can use `py -m venv .venv`, then
  `.venv\Scripts\Activate.ps1` and `python -m pip install -r requirements.txt`.
- `GITHUB_ASSIGNEE` is the GitHub login used to select open assigned issues. The agent
  creates `agent:in-progress` labels while working and excludes agent-managed issues
  from later polls.
- The workflow uses Anthropic models configured independently for evaluation,
  planning, junior development, and judging. `JUNIOR_DEV_MODEL` selects the model
  used to implement each plan task and defaults to `EXECUTION_MODEL`. Plans declare
  sequential acceptance-criterion IDs, map each criterion to an implementation task
  and regression test. The agent derives the total executable task count from
  the parsed plan, reports progress as `Implementation task X of Y`, and splits
  numbered steps with multiple peer bullets into smaller tasks. Junior calls
  run sequentially with up to three calls per task.
- After implementation attempts and regression tests, the current changes and any
  junior-task errors go directly to the judge. There is no separate execution-lead
  review. The judge independently checks the plan against the actual diff and tests,
  returns evidence for every acceptance criterion, and must provide actionable,
  criterion-linked findings when rejecting. It evaluates the requested outcome, not
  one-to-one matching of plan tasks, bullets, and changes. Missing tests are not a
  failure unless the issue or an acceptance criterion explicitly requires adding them;
  test failures still block approval. Changes stay uncommitted during judge cycles;
  staging, committing, branching, and pushing happen only after the final judge
  decision. A junior's no-change response is only a claim: the judge still
  verifies the working tree and does not approve missing requested changes. Judge
  retries remain bounded.
  `JUDGE_MAX_LOOPS` is the maximum number of execution-and-judge cycles for an issue,
  including its first attempt.
  `ANTHROPIC_MAX_TOKENS` controls the output-token limit for subagent responses
  (default 8192); planning has a separate `PLAN_MAX_TOKENS` limit (default
  16384), and execution has an `EXECUTION_MAX_TOKENS` limit (default 32768) for
  generated patches. Set a larger execution limit for unusually large changes if
  the selected model supports it.
  `ANTHROPIC_TIMEOUT_SECONDS` sets the request timeout (default 180 seconds);
  one retry is allowed for transient failures. Logs include elapsed time for
  each model call and regression-test run.
- Start polling with `python agent.py`. The interval is in minutes; the default is
  60. For each eligible issue, the agent clones the repository into a temporary
  directory, writes its plan under `plans/`, runs a supported regression test command,
  then pushes an approved branch and closes the issue for human review. If the judge
  rejects a completed implementation after all review cycles, the agent still commits
  and pushes the changes with a completeness score at the top of the commit message;
  it posts the score, branch, and change summary to the issue and leaves it open with
  `agent:needs-review`. Incomplete execution is not published.
- Logs include issue-prefixed workflow stages and metadata such as issue numbers,
  counts, and outcome statuses. Issue bodies, prompts, model responses, API payloads,
  and credentials are not logged.
- The `.env` file is ignored by Git. Keep credentials out of issue text and repository
  files. Issue text and bounded excerpts of tracked source files are sent to Anthropic;
  confirm this complies with your repository's data policy. The agent runs repository
  test commands locally, so only use it with repositories you trust.
- LangSmith tracing is optional and disabled by default. To enable it, set
  `LANGSMITH_TRACING=true` and provide `LANGSMITH_API_KEY` in `.env`; the key is
  required only when tracing is enabled. `LANGSMITH_PROJECT` selects the project
  (default `feedback-agent`), and `LANGSMITH_ENDPOINT` defaults to
  `https://api.smith.langchain.com`; accounts in another region should set their
  regional endpoint. Install the dependency with the normal
  `python -m pip install -r requirements.txt` setup command.
- Traces are organized by issue, with nested workflow subagents, model calls, Git
  operations, repository-context reads, patch application, and regression tests.
  LangChain's native model runs include prompts, responses, and token usage; the
  workflow spans include role, step/attempt/task metadata, tool outcomes, and
  aggregate token metadata when usage is available. Skills are fixed role-capability
  labels rather than dynamically loaded plugins, and no model-bound tools are
  configured; Git and test operations appear as tool runs. The execution node is an
  orchestration span, not a separate execution-lead review.
- Enabling tracing sends issue text, prompts, repository excerpts, model responses,
  and tool metadata to LangSmith. Configured credentials and common authorization
  header/URL forms are redacted, but redaction cannot guarantee removal of every
  possible secret in repository or issue content. Local logs continue to omit issue
  text, prompts, model responses, and credentials. Repository test subprocesses do
  not inherit LangSmith/LangChain tracing variables or credential-like environment
  variables.