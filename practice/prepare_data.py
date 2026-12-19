import argparse
import csv
import random
import ssl
from io import BytesIO, TextIOWrapper
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
ROOT = "UCI HAR Dataset"
FEATURES = [
    f"{family}-{stat}()-{axis}"
    for family in ("tBodyAcc", "tGravityAcc", "tBodyGyro")
    for stat in ("mean", "std")
    for axis in "XYZ"
] + [
    f"{family}-{stat}()"
    for family in ("tBodyAccMag", "tBodyGyroMag")
    for stat in ("mean", "std")
]


def load_records(source):
    """Прочитать нужные признаки и метки из оригинальных файлов UCI."""
    with ZipFile(source) as outer, ZipFile(BytesIO(outer.read(f"{ROOT}.zip"))) as archive:
        feature_rows = archive.read(f"{ROOT}/features.txt").decode().splitlines()
        positions = {name: int(index) - 1 for index, name in map(str.split, feature_rows)}
        selected = [positions[name] for name in FEATURES]
        activity_rows = archive.read(f"{ROOT}/activity_labels.txt").decode().splitlines()
        activities = dict(map(str.split, activity_rows))

        for split in ("train", "test"):
            directory = f"{ROOT}/{split}"
            with (
                TextIOWrapper(archive.open(f"{directory}/X_{split}.txt")) as features,
                TextIOWrapper(archive.open(f"{directory}/subject_{split}.txt")) as subjects,
                TextIOWrapper(archive.open(f"{directory}/y_{split}.txt")) as labels,
            ):
                for values, subject, label in zip(features, subjects, labels, strict=True):
                    row = values.split()
                    yield [f"subject_{int(subject):02}", *(row[i] for i in selected)], activities[label.strip()]


def main():
    """Подготовить два CSV для самостоятельного прогона."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--archive", type=Path, help="Оригинальный ZIP с UCI, если уже скачан")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()

    if args.archive:
        records = list(load_records(args.archive))
    else:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(SOURCE, timeout=60, context=context) as response:
            records = list(load_records(BytesIO(response.read())))

    rng = random.Random(42)
    for values, _ in records:
        for index in range(1, len(values)):
            if rng.random() < 0.015:
                values[index] = ""
    records.extend(rng.sample(records, 12))
    rng.shuffle(records)

    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / "data.csv").open("w", newline="", encoding="utf-8") as data_file,
        (args.output / "labels.csv").open("w", newline="", encoding="utf-8") as labels_file,
    ):
        data_writer = csv.writer(data_file, delimiter="$", lineterminator="\n")
        labels_writer = csv.writer(labels_file, lineterminator="\n")
        data_writer.writerow(["subj_id", *FEATURES])
        labels_writer.writerow(["activity"])
        for values, label in records:
            data_writer.writerow(values)
            labels_writer.writerow([label])

    print(f"Готово: {len(records):,} строк, {len(FEATURES)} признака → {args.output}")


if __name__ == "__main__":
    main()
