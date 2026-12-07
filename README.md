# Academic Paper Search System (IR course project)

## Status

| Part | Status |
|------|--------|
| Preprocessing (lowercase, tokenize, stop words, Porter stemming) | Done |
| Positional inverted index, per field + combined | Done |
| Boolean retrieval (AND / OR / NOT, parentheses, implicit AND) | Done |
| Phrase search, truncation (`manage*`) | Done |
| Field search (`author:haddad`, `title:"inverted index"`) + year filter | Done |
| TF-IDF + cosine similarity | Done |
| BM25 with tunable k1 and b | Done |
| CLI demo + 12 unit tests | Done |
| Evaluation module (Precision/Recall, charts, relevance judgments) | TODO |
| Search history + BibTeX export | TODO |
| Tkinter GUI | TODO |
| PyInstaller .exe | TODO |
| Replace the sample dataset with the team's real papers | TODO |

`data/papers.json` holds 25 SAMPLE papers for development only. Replace it with real data
using the same fields: id, title, author, year, keywords (list), abstract.

## Run

    pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python cli.py "bm25 length normalization" --model bm25
    python cli.py "manage* AND NOT survey" --model boolean --from 2018
    python cli.py 'author:haddad' --model boolean --field author

## Notes

- Stop words are removed before positions are assigned, so the phrase "information of retrieval"
  matches "information retrieval". This is a documented design choice.
- Stop words inside Boolean queries are ignored (not treated as "match nothing").
- Positions have a gap between fields so a phrase can never match across title and abstract.
