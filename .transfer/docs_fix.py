import sys
def rep(p, old, new):
    s = open(p, encoding="utf-8").read()
    assert old in s, (p, old[:60])
    open(p, "w", encoding="utf-8").write(s.replace(old, new))

which = sys.argv[1]
if which == "ml":
    p = "docs/specs/ml-track.md"
    rep(p, "Source: [`ml/docs/Logbook_Revisao_SR1.pdf`](../Logbook_Revisao_SR1.pdf)",
           "Source: [`docs/Logbook_Revisao_SR1.pdf`](../Logbook_Revisao_SR1.pdf)")
    rep(p, "**Out of scope:** the student simulator, bootstrap dataset, mastery estimation, Smart Review with a custom model, automatic quiz adaptation, Airflow, MQTT, local API, and the technical dashboard.",
           "**Course requirements (2026-11-11):** the course's official ML project specification adds to this contract an EDA notebook over the bootstrap dataset, an Apache Airflow pipeline, an inference API, a dashboard that reads the API with runtime monitoring, and one Docker Compose that starts everything. Where it differs from the SR1 proposal, the course specification wins; the requirements and the gap analysis are in [`../requisitos.md`](../requisitos.md) and the decision in [`../decisoes.md`](../decisoes.md).\n\n"
           "**Out of scope:** the student simulator, mastery estimation, Smart Review with a custom model, automatic quiz adaptation, and MQTT. There is no embedded system to publish to a broker and the app speaks HTTP, so new data reaches the pipeline through the inference API (decision of 2026-11-11).")
    rep(p, "`logbook-ml bench` records the local-execution timings together with the machine specs. `logbook-ml planb-pack` writes",
           "The Logbook's `cmd/logbook-ml bench` records the local-execution timings together with the machine specs, and `cmd/logbook-ml planb-pack` writes")
    rep(p, "(`ml/docs/README.md`, `ml/docs/sr2-rehearsal.md`)", "([`../README.md`](../README.md), [`../sr2-rehearsal.md`](../sr2-rehearsal.md))")
else:
    rep("CONTEXT.md", "the Linear–GitHub issue sync covers `Engineering (LOG)` ↔ `julsales/Logbook`.",
        "the Linear–GitHub issue sync covers `Engineering (LOG)` ↔ `Logbook-Team/Logbook` (moved from `julsales/Logbook` on 2026-11-16).")
    p = "docs/agents/issue-tracker.md"
    rep(p, "(`Engineering (LOG)` ↔ `julsales/Logbook`)", "(`Engineering (LOG)` ↔ `Logbook-Team/Logbook`)")
    rep(p, "this clone targets `julsales/Logbook`.", "this clone targets `Logbook-Team/Logbook` (moved from `julsales/Logbook` on 2026-11-16; the old URL redirects).")
    p = "build/linux/io.github.julsales.logbook.metainfo.xml"
    rep(p, "https://github.com/julsales/Logbook</url>", "https://github.com/Logbook-Team/Logbook</url>")
    rep(p, "https://github.com/julsales/Logbook/issues</url>", "https://github.com/Logbook-Team/Logbook/issues</url>")
