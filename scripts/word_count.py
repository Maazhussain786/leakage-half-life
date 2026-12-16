"""Word count of a Markdown report section.

    python scripts/word_count.py report/midterm_image_section.md

Body text = prose and list items before the References heading. Headings,
table rows, image lines and the figure caption are counted separately.
"""
import re
import sys


def words(s):
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)            # images
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)          # links -> text
    s = re.sub(r"[*_`#>|]", " ", s)
    return [w for w in s.split() if re.search(r"[A-Za-z0-9]", w)]


def main(path):
    body = heads = table = caption = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if re.match(r"^#+\s*\d*\.?\s*References", t):
                break
            if not t:
                continue
            if t.startswith("#"):
                heads += len(words(t))
            elif t.startswith("|"):
                table += len(words(t))
            elif t.startswith("!["):
                continue
            elif t.startswith("*Figure") or t.startswith("*Table"):
                caption += len(words(t))
            else:
                body += len(words(t))
    print(f"body text (excl. references, headings, table, captions): {body}")
    print(f"headings: {heads}  table cells: {table}  captions: {caption}")
    print(f"body + headings + captions: {body + heads + caption}")


if __name__ == "__main__":
    main(sys.argv[1])
