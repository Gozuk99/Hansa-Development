## Linked Issue

Use `Closes #123` only if this PR completes the issue. Use `Refs #123`
for partial work, or write "None" for an untracked change.

## Summary

Describe what changed and why.

## Validation

- [ ] `python tools/validate_pr.py` passes (syntax, lint, changed-file formatting, and tests)
- [ ] GitHub checks passed on the current PR head
- [ ] Type checks pass, where configured
- [ ] Manual smoke test completed, where appropriate

## Scope and Safety

- [ ] This PR contains only changes relevant to the linked issue
- [ ] All supported player counts were considered
- [ ] Save/replay compatibility and deterministic behavior were considered
- [ ] Piece conservation and legal-action boundaries were considered
- [ ] Optional maps/modules remain scoped to configurations that enable them
- [ ] No hidden player information is exposed

## Independent AI Review

- [ ] An advisory fresh-context review was requested
- [ ] The recorded review names the current pull-request head SHA
- [ ] The reviewer compared the complete diff with the linked issue
- [ ] Blocking findings are resolved
- [ ] Major findings are resolved or explicitly acknowledged

The implementation conversation's self-assessment does not count as the
independent review. AI review is not an automated approval or required status
check. Follow [.github/CODEX_REVIEW.md](CODEX_REVIEW.md).
