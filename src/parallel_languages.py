"""Task parallelism: one process per language. Run:  python3 src/parallel_languages.py"""
import os
import time
from multiprocessing import Process, Queue
from pathlib import Path

from tokenizer.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ("English", "Hindi", "Nepali")


def tokenize_language(language, queue):
    start = time.time()
    name = language.lower()
    tok = Tokenizer()
    tok.load(ROOT / f"results/models/balanced_vocabulary_sweep_v1_{name}_separate_vocab_1024.json")
    text = (ROOT / f"data/processed/{name}/test.txt").read_text(encoding="utf-8")[:60_000]
    count = sum(len(tok.encode(text[i:i + 500])) for i in range(0, len(text), 500))
    queue.put((language, os.getpid(), start, time.time(), count))


def report(title, results, begin, total):
    print(f"\n{title}")
    print(f"{'Language':<10}{'Process ID':<12}{'Start (s)':<11}{'End (s)':<9}Tokens")
    for language, pid, start, end, count in sorted(results, key=lambda r: LANGUAGES.index(r[0])):
        print(f"{language:<10}{pid:<12}{start - begin:<11.2f}{end - begin:<9.2f}{count}")
    print(f"Total time: {total:.2f} s")


def main():
    print(f"CPU cores: {os.cpu_count()}")
    queue = Queue()

    begin = time.time()
    results = []
    for language in LANGUAGES:
        tokenize_language(language, queue)
        results.append(queue.get())
    serial = time.time() - begin
    report("SERIAL (one after another)", results, begin, serial)

    begin = time.time()
    workers = [Process(target=tokenize_language, args=(lang, queue)) for lang in LANGUAGES]
    for w in workers:
        w.start()
    results = [queue.get() for _ in workers]
    for w in workers:
        w.join()
    parallel = time.time() - begin
    report("PARALLEL (one process per language)", results, begin, parallel)

    print(f"\nSpeedup = {serial:.2f} / {parallel:.2f} = {serial / parallel:.2f}")
    print(f"Efficiency = speedup / 3 = {serial / parallel / 3:.2f}")


if __name__ == "__main__":
    main()
