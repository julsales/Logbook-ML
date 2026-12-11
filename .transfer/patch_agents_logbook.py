import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
anchor = "### Test-driven development"
assert anchor in s and "### Commits and pull requests" not in s
new = """### Commits and pull requests

- Follow [Conventional Commits](https://www.conventionalcommits.org/) in English for commit messages and pull request titles: `type(scope): summary`, imperative mood, lowercase type, no trailing period, subject up to about 72 characters. Types: `feat`, `fix`, `docs`, `refactor`, `test`, `build`, `ci`, `chore`, `perf`. Examples: `feat(ml): pack the ENEM model for download`, `fix(enem): keep ledor-flagged questions on import`, `docs(ml): document the repository split`.
- Add a body when the why is not obvious from the subject: what changed and why, wrapped at 72 characters.
- Do not add `Co-Authored-By`, "Generated with" or session-link trailers, and never name an AI tool or coding agent in commit messages or pull request titles and descriptions.

"""
s = s.replace(anchor, new + anchor, 1)
open(p, "w", encoding="utf-8").write(s)
