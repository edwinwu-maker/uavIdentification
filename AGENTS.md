# AGENTS.md

Project guidance for coding agents working in this repository.

## Runtime Environment

- On Windows, use the conda environment `droneRFa` for project commands.
- Before running Python scripts, tests, or dependency checks on Windows, activate it:
  ```powershell
  conda activate droneRFa
  ```
- On macOS, use either `~/Desktop/venv` or `~/venv-3.12` for project commands and verification.
  ```bash
  ~/Desktop/venv/bin/python <script-or-command>
  # or
  ~/venv-3.12/bin/python <script-or-command>
  ```
- On macOS, GPU/MPS availability checks may return false inside the Codex default sandbox even when the same virtual environment reports MPS as available in the user's terminal. For MPS/Metal validation, prefer the user's terminal result or run the check outside the sandbox when approval is available.
- Prefer commands that run from the repository root:
  - Windows: `E:\code\python\droneRFa`
  - macOS: `~/Desktop/code/uavIdentification`

## Working Style

- Think before coding. State assumptions when a request is ambiguous.
- Ask before implementing if multiple interpretations could change the result.
- Prefer the simplest change that fully satisfies the request.
- Do not add speculative features, abstractions, configuration, or broad error handling.

## Editing Rules

- Make surgical changes. Touch only files and lines needed for the task.
- Match the existing style and structure of the project.
- Code comments should be Chinese-first when possible; keep necessary English technical terms, but avoid long English-only注释 unless the surrounding file already uses them.
- Add necessary comments for non-obvious code, especially complex logic, important assumptions, GPU/parallel computation details, or behavior that is easy to misuse.
- Keep comments concise and useful. Do not add comments that merely repeat what the code already says.
- When adding or modifying an executable Python script, keep the file header usage examples in sync with the current filename, arguments, and recommended invocation.
- Do not refactor, reformat, or clean up unrelated code.
- Remove only unused imports, variables, or files introduced by your own change.
- If unrelated dead code or suspicious behavior is found, mention it instead of editing it.
- Do not add production `src/` APIs only because ignored or local-only tests import them. First verify the function is required by real application code or the requested feature; otherwise fix the test, skip the ignored test, or report the mismatch.

## Verification

- Define success criteria before non-trivial changes.
- For bug fixes, reproduce the issue when practical, then verify the fix.
- For new behavior, add or run focused tests when the repository supports it.
- On Windows, run verification inside the `droneRFa` conda environment.
- On macOS, run verification with either `~/Desktop/venv` or `~/venv-3.12`.
- If tests under an ignored directory fail because they expect non-existent production APIs, do not make production code satisfy those tests unless the API is part of the actual task requirements.
- If verification cannot be run, explain exactly why.

## Planning

For multi-step work, use a brief plan:

1. Describe the change and its success check.
2. Implement the smallest necessary edit.
3. Run the relevant verification.

These rules are intended to keep diffs small, behavior clear, and project state easy to review.
