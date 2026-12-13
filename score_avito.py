"""Compare predictions with val.csv using the Avito Stepik metric."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NO_PRICE = "NONE"


def read_csv(path, required):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: отсутствуют столбцы {', '.join(sorted(missing))}")

        for row in reader:
            if None in row or any(not row[key] for key in required):
                raise ValueError(f"{path.name}: неполная или некорректная строка {reader.line_num}")
            chat_id = row["chat_id"]
            if chat_id in rows:
                raise ValueError(f"{path.name}: повторяется chat_id {chat_id!r}")
            rows[chat_id] = row
    if not rows:
        raise ValueError(f"{path.name}: файл не содержит ответов")
    return rows


def evaluate(expected, predicted):
    missing = expected.keys() - predicted.keys()
    extra = predicted.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"chat_id не совпадают: пропущено {len(missing)}, лишних {len(extra)}")

    counts = defaultdict(lambda: [0, 0, 0])
    exact = 0

    for chat_id, row in expected.items():
        vertical = row["vertical"]
        if vertical not in VERTICALS:
            raise ValueError(f"Неизвестная категория {vertical!r} у chat_id {chat_id!r}")
        target = row["target"]
        guess = predicted[chat_id]["target_price"]

        # Compare the original strings as read from CSV, including spaces and currency.
        exact += guess == target
        counts[vertical][0] += guess != NO_PRICE
        counts[vertical][1] += target != NO_PRICE
        counts[vertical][2] += guess == target and target != NO_PRICE

    results = {}
    for vertical in VERTICALS:
        p, t, c = counts[vertical]
        results[vertical] = (2 * c / (p + t) if p + t else 0.0, p, t, c)

    macro_f1 = sum(result[0] for result in results.values()) / len(VERTICALS)
    return macro_f1, exact / len(expected), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path, help="val.csv с колонками chat_id, vertical, target")
    parser.add_argument("predictions", type=Path, nargs="+", help="CSV с колонками chat_id, target_price")
    args = parser.parse_args()

    try:
        expected = read_csv(args.validation, ("chat_id", "vertical", "target"))
        for path in args.predictions:
            predicted = read_csv(path, ("chat_id", "target_price"))
            macro_f1, exact_match, results = evaluate(expected, predicted)

            print(f"\n{path}")
            print(f"{'Категория':<12} {'F1':>9} {'P':>6} {'T':>6} {'C':>6}")
            for vertical, (f1, p, t, c) in results.items():
                print(f"{vertical:<12} {f1:9.6f} {p:6} {t:6} {c:6}")
            print(f"Макро-F1 Stepik: {macro_f1:.6f}")
            print(f"Точные совпадения по всем строкам: {exact_match:.6f}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
