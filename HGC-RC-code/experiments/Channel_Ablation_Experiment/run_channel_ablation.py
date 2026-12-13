"""Run the CCSILD7 -2 dB CrossSense channel ablation, resuming completed cases."""

import csv
import itertools
import json
import statistics
from pathlib import Path

import matplotlib
import numpy as np
import torch

import cross_train_0 as train

matplotlib.use("Agg")
import cross_test_0 as test


# CCSILD7/dataset.py stores raw channels 2, 3, 4, 5 in this order.
RAW_CHANNELS = (2, 3, 4, 5)
SEEDS = (42, 123, 2024, 3407, 10007)
COMBINATIONS = tuple(
    channels
    for count in range(1, len(RAW_CHANNELS) + 1)
    for channels in itertools.combinations(RAW_CHANNELS, count)
)
METRICS = ("accuracy", "macro_f1", "weighted_f1")
RESULTS = Path(__file__).resolve().parent / "channel_ablation_results"


def open_dataset(data_path, label_path):
    data = np.load(data_path, mmap_mode="r")
    labels = np.load(label_path).astype(np.float32)
    if data.ndim != 4 or data.shape[1] != len(RAW_CHANNELS):
        raise ValueError(f"Expected four preprocessed channels in {data_path}, got {data.shape}")
    if labels.ndim != 2 or data.shape[0] != labels.shape[0]:
        raise ValueError(f"Labels in {label_path} do not match {data_path}")
    return data, labels


def select_channels(data, channels):
    selected = np.empty((len(data), len(channels), *data.shape[2:]), dtype=np.float32)
    for position, channel in enumerate(channels):
        selected[:, position] = data[:, RAW_CHANNELS.index(channel)]
    return selected


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_summaries(results):
    rows = sorted(results.values(), key=lambda row: (row["channel_count"], row["channels"], row["seed"]))
    write_csv(RESULTS / "per_seed.csv", rows)
    summary = []
    for channels in COMBINATIONS:
        runs = [results[channels, seed] for seed in SEEDS if (channels, seed) in results]
        if not runs:
            continue
        row = {"channel_count": len(channels), "channels": str(list(channels)), "seed_count": len(runs)}
        for metric in METRICS:
            values = [run[metric] for run in runs]
            row[f"{metric}_mean"] = statistics.mean(values)
            row[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else ""
        differences = [
            100 * (run["accuracy"] - results[RAW_CHANNELS, run["seed"]]["accuracy"])
            for run in runs
            if (RAW_CHANNELS, run["seed"]) in results
        ]
        row["accuracy_vs_baseline_mean_pp"] = statistics.mean(differences) if differences else ""
        summary.append(row)
    write_csv(RESULTS / "summary.csv", summary)


def run_case(channels, seed, train_data, test_data, case_dir):
    parameters = train.Parameters()
    parameters.teacher_weight = case_dir / "best_teacher.pth"
    parameters.teacher_weight.unlink(missing_ok=True)
    train.SEED = seed
    train.set_seed(seed)
    train.main(
        parameters,
        dataset=(select_channels(train_data[0], channels), train_data[1]),
        checkpoint_dir=case_dir,
    )

    checkpoint = torch.load(parameters.teacher_weight, map_location="cpu", weights_only=True)
    num_classes = train_data[1].shape[1]
    model = train.CrossSense(in_channels=len(channels), num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state"])
    model.to(test.device)
    loader = test.build_loader(select_channels(test_data[0], channels), test_data[1].argmax(axis=1))
    metrics = test.run_test(
        model, loader, [f"Class_{index}" for index in range(num_classes)],
        case_dir / "classification.txt", case_dir / "confusion_matrix.png", return_metrics=True,
    )
    return {
        "channel_count": len(channels),
        "channels": str(list(channels)),
        "seed": seed,
        "best_epoch": checkpoint["epoch"],
        "val_accuracy": checkpoint["val_acc"],
        "val_loss": checkpoint["val_loss"],
        **metrics,
    }


def main():
    train_paths = train.Parameters()
    test_paths = test.Parameterstest()
    train_data = open_dataset(train_paths.data_paths[0], train_paths.label_paths[0])
    test_data = open_dataset(test_paths.data_npy, test_paths.label_npy)
    if train_data[1].shape[1] != test_data[1].shape[1]:
        raise ValueError("Training and test labels have different class counts")
    print(f"CrossSense | -2 dB | {train.device} | raw channels {RAW_CHANNELS} | seeds {SEEDS}")
    print(f"Train/validation source {train_data[0].shape}; test source {test_data[0].shape}")

    results = {}
    ordered_channels = (RAW_CHANNELS, *COMBINATIONS[:-1])
    cases = list(itertools.product(ordered_channels, SEEDS))
    for index, (channels, seed) in enumerate(cases, start=1):
        case_dir = RESULTS / ("channels_" + "_".join(map(str, channels))) / f"seed_{seed}"
        case_dir.mkdir(parents=True, exist_ok=True)
        result_path = case_dir / "result.json"
        print(f"Case {index}/{len(cases)} | channels={list(channels)} | seed={seed}")
        if result_path.is_file():
            row = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            row = run_case(channels, seed, train_data, test_data, case_dir)
            temporary = result_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            temporary.replace(result_path)
        results[channels, seed] = row
        write_summaries(results)
        print(f"Completed {index}/{len(cases)} | test accuracy={row['accuracy']:.4%}")
    print(f"Finished all {len(results)} runs. Results: {RESULTS}")


if __name__ == "__main__":
    main()
