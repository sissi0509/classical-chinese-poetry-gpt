"""All data prep in one command. Run once (and again only if the data or the pipeline changes).

    .venv/bin/python prepare_data.py

1. preprocess   data/raw/        -> data/poems.jsonl (+ data/report.md)   merge, simplify, clean, dedup
2. vocab        data/poems.jsonl -> data/vocab.json                        1 character = 1 token
3. split        data/poems.jsonl -> data/split/{train,val,test}.jsonl      stratified 80/10/10

train.py only reads data/vocab.json and data/split/ - it never re-splits.
"""
import preprocess.run
import split
import tokenizer


def main():
    for title, step in (("1/3 preprocess", preprocess.run.main),
                        ("2/3 vocab", tokenizer.main),
                        ("3/3 split", split.main)):
        print(f"\n===== {title} =====")
        step()


if __name__ == "__main__":
    main()
