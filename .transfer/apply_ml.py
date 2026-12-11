"""Doc edits applied in a Logbook-ML worktree (run from its root)."""
import os
def rep(p, old, new):
    s = open(p, encoding="utf-8").read()
    assert old in s, (p, old[:70])
    open(p, "w", encoding="utf-8").write(s.replace(old, new, 1))

rep("docs/specs/ml-track.md", "and the decision in [`../decisoes.md`](../decisoes.md).",
    "and the decision in [ADR 0005](../decisions/0005-course-specification-for-the-ml-project.md).")
rep("AGENTS.md", "## Git conventions", """## Decisions

- Every durable decision about training, data or evaluation is an ADR in `docs/decisions/`, copied from `docs/decisions/template.md` with the next number and listed in `docs/decisions/README.md` ([0011](docs/decisions/0011-record-decisions-as-adrs.md)).
- Never rewrite an accepted ADR. A decision that changes gets a new ADR, and the old one is marked `Superseded by` it.
- Decisions about the app itself belong in the Logbook's `docs/decisions/`, not here.
- `python3 src/check_decisions.py` (also run by `src/testes.sh` and CI) fails on a malformed, unindexed or misnumbered ADR.

## Git conventions""")
rep("src/testes.sh", '(cd "$REPO/src/enem" && python3 -m unittest -v)', 'python3 "$REPO/src/check_decisions.py"\n(cd "$REPO/src/enem" && python3 -m unittest -v)')
os.remove("docs/decisoes.md")
print("ok")
