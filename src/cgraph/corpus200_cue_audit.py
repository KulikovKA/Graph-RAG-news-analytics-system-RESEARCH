"""Отдельные буквальные подсказки к источникам старых multi-hop вопросов."""

import argparse
from collections import Counter
from pathlib import Path
import re

from tqdm import tqdm

from .corpus200_hop_extension import load_inputs, write_rows
from .corpus200_ragas_api import json_text


STOP = frozenset("""about after also among analyzed based before both data difference different during each
evaluation first for from had has have high how improved into its known like more model models new one
other outcome paper particular results reported same second separate shows study than that the their them
these they this those three two used using what when where which while who will with within would""".split())


def phrases(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    for size in (1, 2, 3, 4):
        for start in range(len(words) - size + 1):
            sequence = words[start:start+size]
            count = sum(word not in STOP and word.isalpha() and len(word) >= 3 for word in sequence)
            if count >= min(2, size):
                yield " ".join(sequence)


def screen(questions, documents):
    words = {key: set(phrases(f"{doc['title']} {doc['text']}")) for key, doc in
             tqdm(documents.items(), desc="Словари корпуса", unit="документ")}
    frequencies = Counter(word for inventory in words.values() for word in inventory)
    for item in tqdm(questions, desc="Подсказки исходных вопросов", unit="вопрос"):
        if item["question_type"] == "single_hop_specific":
            continue
        query = set(phrases(item["question"]))
        ids = item["document_ids"]
        cues = {}
        for source in ids:
            candidates = query & words[source]
            distinctive = (phrase for phrase in candidates if frequencies[phrase] <= 4
                           and (" " in phrase or len(phrase) >= 6)
                           and all(phrase not in words[other] for other in ids if other != source))
            cues[source] = sorted(distinctive, key=lambda x: (frequencies[x], -len(x.split()), x))[:6]
        yield dict(question_id=item["question_id"], question_type=item["question_type"], variant=item["variant"],
                   cues=cues, has_separate_lexical_cues=bool(cues) and all(cues.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("Нужен новый выходной файл")
    questions, documents, _ = load_inputs(args.documents)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = list(screen(questions, documents))
    write_rows(args.output, results)
    print(json_text(dict(questions=len(results), both_cued=sum(row["has_separate_lexical_cues"] for row in results))))


if __name__ == "__main__":
    main()
