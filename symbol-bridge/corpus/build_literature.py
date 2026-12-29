#!/usr/bin/env python3
# Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
# Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
"""Build licence-clean literature corpus for Phase Forge.

Sources: Project Gutenberg public-domain classics (downloaded pg*.txt,
headers/footers stripped) + Americo's own manuscripts (modern literature:
The Secret Route, The Lion of the Sea, Salazar, Delgado, Liburu Zaharra,
Hesiod compilation). No pirated modern copyrighted text; CC-NC works are
deliberately excluded because Phase Forge is a commercial product.
Output: literature-train.txt / literature-test.txt (every 10th 2000-char
chunk held out as test) + SOURCES.md manifest with counts.
"""
import re, unicodedata, pathlib
ROOT = pathlib.Path(__file__).resolve().parent
WS = ROOT.parent.parent

def clean(text):
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    text = (text.replace('\u201c','"').replace('\u201d','"')
            .replace('\u2018',"'").replace('\u2019',"'")
            .replace('\u2014','-').replace('\u2013','-').replace('\u2026','...'))
    text = re.sub(r'!\[.*?\]\(.*?\)', ' ', text)          # md images
    text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)        # md links
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.M)     # md headings
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip() + '\n'

def gutenberg(path):
    t = path.read_text(encoding='utf-8', errors='ignore')
    m = re.search(r'\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*', t, re.S)
    if m: t = t[m.end():]
    m = re.search(r'\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK', t)
    if m: t = t[:m.start()]
    return t

SOURCES = [
    # (label, licence, path, cap_chars, gutenberg?)
    ("Pride and Prejudice - Jane Austen (1813)", "Project Gutenberg #1342, public domain", ROOT/"gutenberg/pg1342.txt", 250_000, True),
    ("Moby Dick - Herman Melville (1851)", "Project Gutenberg #2701, public domain", ROOT/"gutenberg/pg2701.txt", 250_000, True),
    ("Frankenstein - Mary Shelley (1818)", "Project Gutenberg #84, public domain", ROOT/"gutenberg/pg84.txt", 250_000, True),
    ("The Adventures of Sherlock Holmes - Arthur Conan Doyle (1892)", "Project Gutenberg #1661, public domain", ROOT/"gutenberg/pg1661.txt", 250_000, True),
    ("Great Expectations - Charles Dickens (1861)", "Project Gutenberg #1400, public domain", ROOT/"gutenberg/pg1400.txt", 250_000, True),
    ("Heart of Darkness - Joseph Conrad (1899)", "Project Gutenberg #219, public domain", ROOT/"gutenberg/pg219.txt", 250_000, True),
    ("Dubliners - James Joyce (1914)", "Project Gutenberg #2814, public domain", ROOT/"gutenberg/pg2814.txt", 250_000, True),
    ("Alice's Adventures in Wonderland - Lewis Carroll (1865)", "Project Gutenberg #11, public domain", ROOT/"gutenberg/pg11.txt", 250_000, True),
    ("The Great Gatsby - F. Scott Fitzgerald (1925)", "Project Gutenberg #64317, public domain in the USA", ROOT/"gutenberg/pg64317.txt", 250_000, True),
    ("The Secret Route - A.N.F. Simoes (modern, his own)", "Americo's own manuscript", WS/"books/secret-route-redo/source/original.txt", 250_000, False),
    ("The Lion of the Sea - A.N.F. Simoes (modern, his own)", "Americo's own manuscript", WS/"albuquerque-saga/manuscript.md", 300_000, False),
    ("The Political Doctrine of Salazar - A.N.F. Simoes (his own)", "Americo's own manuscript", WS/"salazar-doctrine/manuscript-gibbon.md", 300_000, False),
    ("Humberto Delgado - A.N.F. Simoes (Portuguese, his own)", "Americo's own manuscript", WS/"humberto-delgado/manuscript.md", 200_000, False),
    ("Liburu Zaharra - OLYSSIPO (his own)", "Americo's own manuscript", WS/"european-classics/Liburu-Zaharra-Manuscript-2026-12-17.md", 200_000, False),
]

def main():
    chunks_train, chunks_test, manifest = [], [], []
    total = 0
    for label, licence, path, cap, is_pg in SOURCES:
        if not path.exists():
            manifest.append(f"- MISSING {label}: {path}"); continue
        raw = gutenberg(path) if is_pg else path.read_text(encoding='utf-8', errors='ignore')
        text = clean(raw)[:cap]
        total += len(text)
        manifest.append(f"- {label} | {licence} | {len(text)} chars used")
        for i in range(0, len(text), 2000):
            chunk = text[i:i+2000]
            (chunks_test if (i//2000) % 10 == 9 else chunks_train).append(chunk)
    # Hesiod compilation (his own european-classics manuscript)
    hes = sorted((WS/"european-classics/manuscript/book-I-beginnings").glob("*.md"))
    if hes:
        text = clean("\n".join(p.read_text(encoding='utf-8', errors='ignore') for p in hes))[:200_000]
        total += len(text)
        manifest.append(f"- Hesiod / Homeric Hymns compilation - OLYSSIPO (his own) | Americo's own manuscript | {len(text)} chars used")
        for i in range(0, len(text), 2000):
            (chunks_test if (i//2000) % 10 == 9 else chunks_train).append(text[i:i+2000])
    train = "".join(chunks_train); test = "".join(chunks_test)
    (ROOT/"literature-train.txt").write_text(train, encoding='utf-8')
    (ROOT/"literature-test.txt").write_text(test, encoding='utf-8')
    (ROOT/"SOURCES.md").write_text(
        "# Literature corpus sources (licence-clean)\n\n" + "\n".join(manifest) +
        f"\n\nTotal used {total} chars; train {len(train)}, held-out test {len(test)} "
        "(every 10th 2000-char chunk). No pirated modern copyrighted text. "
        "CC-NC works excluded: Phase Forge is commercial.\n", encoding='utf-8')
    print(f"total {total} train {len(train)} test {len(test)}")

if __name__ == "__main__":
    main()
