#!/usr/bin/env python3
"""Build the merged ENEM dataset (2009-2017, 2022-2025) as JSONL per edition.

Sources, all read through the Hugging Face datasets server (no API key):
  - maritaca-ai/enem            2022, 2023, 2024 (preferred where editions overlap)
  - rlimazzz/enem-2025-d1/d2-multimodal   2025
  - eduagarcia/enem_challenge   2009-2017 (and 2022/2023, used only to fill gaps)

Every record gets an explicit "area" (humanas, natureza, linguagens,
matematica), "subject" when the source names one (Inglês, Espanhol), and
"source". Records that need an image are marked "IU": true so enem-import
skips them, as it does for maritaca-ai/enem. Output files are named
<edition>.jsonl (2016 includes its second application as "aplicacao2_..."),
plus MANIFEST.json with counts per source, edition and area.

Usage: python3 src/enem/enem_dataset.py [--out data/enem]
Only the Python standard library is used.
"""

import argparse
import ast
import collections
import json
import os
import pathlib
import re
import tempfile
import time
import urllib.parse
import urllib.request

API = "https://datasets-server.huggingface.co"
PAGE = 100
AREAS = ("linguagens", "humanas", "natureza", "matematica")
IMAGE_HINT = re.compile(r"\[\[\s*placeholder\s*\]\]|!\[|\bimagem\b.*\bdispon", re.IGNORECASE)


def get_json(path, **params):
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def rows(dataset):
    for entry in get_json("splits", dataset=dataset).get("splits", []):
        offset = 0
        while True:
            page = get_json("rows", dataset=dataset, config=entry["config"], split=entry["split"], offset=offset, length=PAGE)
            batch = page.get("rows", [])
            for item in batch:
                yield entry["config"], item["row"]
            offset += len(batch)
            if not batch or offset >= page.get("num_rows_total", offset):
                break


def area_for(year, number):
    """Area by question number, in each edition's block order (blue booklet):
    2009 opens with Natureza then Humanas; 2010-2016 with Humanas then
    Natureza; from 2017, Linguagens, Humanas, Natureza, Matemática. Checked
    by embedding each 45-question block against the 2022-2025 areas."""
    if year <= 2009:
        blocks = ("natureza", "humanas", "linguagens", "matematica")
    elif year <= 2016:
        blocks = ("humanas", "natureza", "linguagens", "matematica")
    else:
        blocks = AREAS
    if 1 <= number <= 180:
        return blocks[(number - 1) // 45]
    return None


def area_from_label(label):
    low = (label or "").lower()
    for marker, area in (("human", "humanas"), ("natur", "natureza"), ("matem", "matematica"), ("lingu", "linguagens")):
        if marker in low:
            return area
    return None


def subject_from_label(label):
    return label.split(" - ", 1)[1].strip() if label and " - " in label else ""


def as_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.startswith("["):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
    return []


def record(edition, number, question, alternatives, label, area, source, subject="", image=False, prefix="questao"):
    return {
        "id": f"{prefix}_{number:02d}",
        "exam": str(edition),
        "number": number,
        "area": area,
        "subject": subject,
        "question": question.strip(),
        "alternatives": [a.strip() for a in alternatives],
        "label": (label or "").strip().upper(),
        "IU": bool(image) or bool(IMAGE_HINT.search(question)),
        "figures": [],
        "source": source,
    }


def from_maritaca():
    for config, row in rows("maritaca-ai/enem"):
        number = int(re.sub(r"\D", "", row["id"]) or 0)
        edition = int(config)
        yield edition, record(
            edition, number, row["question"], row["alternatives"], row["label"], area_for(edition, number),
            "maritaca-ai/enem", image=row.get("IU") or bool(row.get("figures")),
        ) | {"ledor": bool(row.get("ledor"))}


def from_rlimazzz():
    for day in ("d1", "d2"):
        for _, row in rows(f"rlimazzz/enem-2025-{day}-multimodal"):
            number = int(row["num"])
            image = row.get("statement_image") not in (None, "None", "") or bool(as_list(row.get("alternatives_images")))
            label = row.get("subject", "")
            subject = subject_from_label(label)
            prefix = "questao" if not subject else f"{subject.lower()}_questao"
            yield 2025, record(
                2025, number, row["statement"], as_list(row["alternatives_text"]), row["answer"],
                area_from_label(label) or area_for(2025, number), f"rlimazzz/enem-2025-{day}-multimodal",
                subject=subject, image=image, prefix=prefix,
            )


def from_challenge():
    for _, row in rows("eduagarcia/enem_challenge"):
        if str(row.get("nullified")) not in ("None", "False", "", "0"):
            continue
        exam = str(row["exam_id"])
        edition = int(exam.split("_")[0])
        number = int(row["question_number"])
        choices = row["choices"] if isinstance(row["choices"], dict) else ast.literal_eval(row["choices"])
        prefix = "aplicacao2_questao" if exam.endswith("_2") else "questao"
        yield edition, record(
            edition, number, row["question"], choices["text"], row["answerKey"], area_for(edition, number),
            "eduagarcia/enem_challenge", prefix=prefix,
        )


def write_atomic(target, records):
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False)
    partial = pathlib.Path(handle.name)
    try:
        with handle:
            for r in records:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/enem", help="output directory")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    by_edition = collections.defaultdict(dict)
    # Order sets precedence: the first source to give an (edition, id) wins.
    for source in (from_maritaca, from_rlimazzz, from_challenge):
        for edition, r in source():
            if len(r["alternatives"]) != 5 or r["label"] not in "ABCDE" or not r["label"] or r["area"] not in AREAS:
                continue
            by_edition[edition].setdefault(r["id"], r)

    manifest = {"sources": ["maritaca-ai/enem", "rlimazzz/enem-2025-d1-multimodal", "rlimazzz/enem-2025-d2-multimodal", "eduagarcia/enem_challenge"],
                "editions": {}}
    for edition in sorted(by_edition):
        records = sorted(by_edition[edition].values(), key=lambda r: (r["number"], r["id"]))
        write_atomic(out / f"{edition}.jsonl", records)
        text_only = [r for r in records if not r["IU"]]
        manifest["editions"][str(edition)] = {
            "records": len(records),
            "text_only": len(text_only),
            "by_area": dict(collections.Counter(r["area"] for r in text_only)),
            "by_source": dict(collections.Counter(r["source"] for r in records)),
        }
        print(f"{edition}: {len(records)} records, {len(text_only)} text-only")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
