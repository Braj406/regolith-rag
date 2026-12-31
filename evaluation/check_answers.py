"""Test the AI's final answers, not just the search.

Three steps, run one at a time:

python -m evaluation.check_answers ask      ask the AI the questions and save its answers
python -m evaluation.check_answers grade    read each answer and grade it yourself
python -m evaluation.check_answers report   show the scores

Answers are saved after every question. If you run out of free AI requests,
run "ask" again later and it carries on from where it stopped.

Changed the prompt, the model or the search? Use a new name, so you can
compare: python -m evaluation.check_answers ask --name new_prompt

After improving things with the same questions for a while, check with new ones
by adding a different --seed, such as: --name fresh --seed 7
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

from rag.errors import RagError, run
from rag.settings import AI_MODEL, PAPERS_FOLDER, RESULTS_FOLDER, TOP

NORMAL_COUNT = 10   # how many normal questions to ask, besides the trick ones
PAUSE = 5           # seconds between questions, to respect the per-minute limit
GRADES = {"r": "right", "p": "partly", "w": "wrong"}


def choose_questions(seed):
    """Pick the questions: a random set of normal ones, and all the trick ones.

    Parameters:
        seed: any number; the same number always picks the same questions

    Returns:
        a list of (kind, question, accepted answers), where kind is
        "normal" or "trick"
    """
    from evaluation.check_search import load_questions
    questions = load_questions("dev")
    normal = random.Random(seed).sample(questions, min(NORMAL_COUNT, len(questions)))
    return ([("normal", question, answers) for question, answers in normal]
            + [("trick", question, []) for question, answers in load_questions("no_answer")])


def load_records(path):
    """Return the saved answers, or an empty list if there are none yet."""
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RagError(f"{path} is damaged. Rename it, then start again.") from error


def save_records(path, records):
    """Save all the answers and grades to a file."""
    path.parent.mkdir(exist_ok=True)
    # Save under another name first, so stopping halfway can't ruin saved grades
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    unfinished.replace(path)


def cited_numbers(answer):
    """Return the source numbers an answer cites, so "[1, 3]" gives [1, 3]."""
    numbers = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        numbers.update(int(number) for number in re.findall(r"\d+", group))
    return sorted(numbers)


def says_unknown(answer):
    """Return True if the answer admits that it doesn't know."""
    return "i don't know" in answer.lower().replace("\u2019", "'")


def ask(path, seed):
    """Ask every question that has no saved answer yet.

    Parameters:
        path: the file to save the answers in
        seed: decides which normal questions are asked
    """
    # Imported here because loading the models is slow, and only this step needs them
    from rag.ask_ai import ask_ai
    from evaluation.check_search import found_in_top
    from rag.chunking import load_papers
    from rag.embeddings import load_vectors, rerank_search
    from rag.prompt import build_prompt

    records = load_records(path)
    done = {record["question"] for record in records}
    waiting = [item for item in choose_questions(seed) if item[1] not in done]
    print(f"{len(done)} already answered, {len(waiting)} to go.")
    if not waiting:
        return

    chunks = load_papers(PAPERS_FOLDER)
    vectors = load_vectors(chunks)
    for kind, question, answers in waiting:
        results = rerank_search(chunks, vectors, question)[:TOP]
        try:
            answer = ask_ai(build_prompt(question, results))
        except RagError as error:
            print(f"\nStopped, the AI didn't answer: {error}")
            print("Your answers so far are saved. Run this again later to continue.")
            return
        records.append({
            "kind": kind,
            "question": question,
            "expected": answers,
            "answer": answer,
            "model": AI_MODEL,
            # For normal questions: did the search give the AI the right passage?
            "passage_found": found_in_top(results, answers) if answers else None,
            "sources": [{"title": title, "text": text} for score, title, sentence, text in results],
            "grade": None,
            "citations_ok": None,
        })
        save_records(path, records)
        print(f"Saved: {question}")
        time.sleep(PAUSE)
    print(f"\nAll done! Next: python -m evaluation.check_answers grade --name {path.stem}")


def choose(message, options):
    """Keep asking until the person types one of the options."""
    while True:
        reply = input(message).strip().lower()
        if reply in options:
            return reply
        print("Please type one of:", ", ".join(options))


def grade(path):
    """Show each ungraded answer and save the grade the person gives it."""
    records = load_records(path)
    waiting = [record for record in records if record["grade"] is None]
    if not records:
        print(f"No saved answers called {path.stem}. Check the --name you used with ask.")
        return
    if not waiting:
        print(f"Every answer in {path.stem} is already graded. For another set, add its --name.")
        return
    print(f"{len(waiting)} to grade. Type q at any time to stop; your grades are saved.")

    for number, record in enumerate(waiting, start=1):
        print("\n" + "=" * 70)
        print(f"{number} of {len(waiting)} ({record['kind']}): {record['question']}")
        if record["kind"] == "trick":
            print("\nSHOULD SAY: I don't know, or that the question is mistaken")
        else:
            print("\nLOOK FOR:", " or ".join(record["expected"]))
        print("\nAI SAID:", record["answer"])

        cited = cited_numbers(record["answer"])
        for source_number in cited:
            if 1 <= source_number <= len(record["sources"]):
                source = record["sources"][source_number - 1]
                print(f"\nSOURCE [{source_number}] {source['title']}\n{source['text']}")
            else:
                print(f"\nSOURCE [{source_number}] DOES NOT EXIST")

        reply = choose("\nGrade: r = right, p = partly right, w = wrong: ", [*GRADES, "q"])
        if reply == "q":
            return
        if cited:
            citations = choose("Do the cited sources back up the answer? y / n: ", ["y", "n", "q"])
            if citations == "q":
                return   # this answer stays ungraded, so it comes up again
            record["citations_ok"] = citations == "y"
        record["grade"] = GRADES[reply]
        save_records(path, records)
    print(f"\nAll graded! Next: python -m evaluation.check_answers report --name {path.stem}")


def report(path):
    """Print the scores, and list every answer that wasn't fully right."""
    records = load_records(path)
    graded = [record for record in records if record["grade"]]
    if not graded:
        print(f"No grades yet. Run: python -m evaluation.check_answers grade --name {path.stem}")
        return
    if len(graded) < len(records):
        print(f"Note: only {len(graded)} of {len(records)} answers are graded so far.\n")

    def share(group, test):
        """Return text like "8 of 10" for how many records pass a test."""
        return f"{sum(1 for record in group if test(record))} of {len(group)}"

    def is_right(record):
        return record["grade"] == "right"

    normal = [record for record in graded if record["kind"] == "normal"]
    trick = [record for record in graded if record["kind"] == "trick"]
    found = [record for record in normal if record["passage_found"]]
    lost = [record for record in normal if not record["passage_found"]]
    cited = [record for record in graded if record["citations_ok"] is not None]
    bad_numbers = [record for record in graded
                   if any(not 1 <= n <= len(record["sources"]) for n in cited_numbers(record["answer"]))]
    uncited = [record for record in normal
               if not cited_numbers(record["answer"]) and not says_unknown(record["answer"])]

    print("Normal questions right:       ", share(normal, is_right))
    print("  when search found the page: ", share(found, is_right))
    print("  when search missed it:      ", share(lost, is_right))
    # With no right passage to read, admitting it is the best the AI can do
    print("  missed, and it admitted it: ", share(lost, lambda record: says_unknown(record["answer"])))
    print("Trick questions handled right:", share(trick, is_right))
    print("Citations that back it up:    ", share(cited, lambda record: record["citations_ok"]))
    print("Cited a source we never sent: ", len(bad_numbers))
    print("Gave an answer with no source:", len(uncited))

    print("\nNot fully right, or with bad citations:")
    for record in graded:
        if not is_right(record) or record["citations_ok"] is False:
            print(f"\n- {record['question']}  [{record['grade']}]")
            print(f"  search found the page: {record['passage_found']}, citations ok: {record['citations_ok']}")
            print(f"  AI said: {record['answer'][:300]}")


def main():
    """Read the step and the options from the command, then run that step."""
    parser = argparse.ArgumentParser(description="Test the AI's final answers.")
    parser.add_argument("step", choices=["ask", "grade", "report"])
    parser.add_argument("--name", default="first_test", help="name for this set of answers")
    parser.add_argument("--seed", type=int, default=42, help="change this to ask different normal questions")
    options = parser.parse_args()
    path = Path(RESULTS_FOLDER) / f"{options.name}.json"
    if options.step == "ask":
        ask(path, options.seed)
    elif options.step == "grade":
        grade(path)
    else:
        report(path)


if __name__ == "__main__":
    run(main)
