# Code Review & Approval Guidelines

This document defines the quality gate required before any Pull Request (PR) can be approved and merged into `main`. Every PR requires **at least 1 approving review** from a teammate with write access.

---

## 1. Mandatory Review Criteria

Before clicking **Approve**, the reviewer must verify all five dimensions:

1. **PR & Git Hygiene**
   * Branch name follows `feature/<name>`, `fix/<name>`, or `docs/<name>`.
   * PR description follows `.github/pull_request_template.md` and links an Issue (`Closes #<id>`).
   * Commits are atomic, meaningful, and authored exclusively under the contributor's personal GitHub account.
2. **Architectural & Contract Alignment (`ADR-001`)**
   * Files reside strictly in their designated directories (`backend/app/`, `frontend/components/`, `tests/`, `docs/`).
   * Python function signatures and REST JSON schemas match `docs/architecture-decision.md`.
   * No black-box modeling wrappers (e.g., `statsmodels`) are used in core computation modules.
3. **Mathematical & Statistical Accuracy**
   * Sign conventions for $\mathrm{AR}(p)$ and $\mathrm{MA}(q)$, hierarchy principle, $0.4n$ burn-in, $n-1$ autocovariance denominator, and $\pm 1.96/\sqrt{n}$ bounds strictly match the lecture notes.
4. **Clean Code & Maintainability**
   * Python modules follow PEP 8 naming, clear docstrings, type hints, and input validation (no silent `NaN`/`Inf` propagation).
   * Frontend JS uses clean ES6 modules, separates UI state from plotting logic, and avoids hardcoded magic numbers.
   * No leftover debug prints (`print()`, `console.log()`), unused imports, or dead code.
5. **Verification & Testing**
   * All relevant `pytest` suites pass locally and in GitHub Actions CI.
   * Edge cases (e.g., non-stationary coefficients, $d \in \{0,1,2\}$, non-zero mean, empty arrays) are handled cleanly.

---

## 2. Standard Review Comment Templates

Reviewers should use one of the following templates when submitting their review under **Files changed → Review changes**.

### Template A: Standard Approval (`Approve`)
```markdown
### Review Status: Approved

- **PR & Branch Compliance:** Branch naming, linked issue, and commit authorship verified.
- **Architecture & Structure:** Changes fit cleanly into the repository layout and comply with `ADR-001`.
- **Code Quality & Math Logic:** Code is readable, modular, and formulas/edge cases align with the course notes.
- **Verification:** Tests and checks verified without regressions.

Ready to merge into `main`.
```

### Template B: Approval with Minor Non-Blocking Suggestions (`Approve`)
```markdown
### Review Status: Approved (with minor suggestions)

- Core implementation, structure, and mathematical logic are solid and comply with `ADR-001`.
- **Optional Polish (non-blocking):**
  - `<file>:<line>` — <brief suggestion for readability or naming>

Good to merge as-is or after addressing the minor note above.
```

### Template C: Changes Required Before Merge (`Request changes`)
```markdown
### Review Status: Changes Requested

Thanks for the work on this PR. Before approving and merging into `main`, please address the following items:

1. **[Blocking - Correctness/Contract]:** `<file>:<line>` — <describe deviation from ADR-001 or lecture notes>
2. **[Blocking - Clean Code/Tests]:** `<file>:<line>` — <describe missing test, edge case, or formatting issue>

Once pushed, please re-request review so we can approve and merge promptly.
```

---

## 3. Review SLA & Conflict Resolution

* **Turnaround Time:** Aim to review assigned PRs within **24–48 hours** so teammates are not blocked.
* **No Self-Merges:** Authors must never approve their own code.
* **Stale Approvals:** If major logic changes are pushed after an approval, request a quick re-review before merging.
