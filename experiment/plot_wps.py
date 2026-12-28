
#!/usr/bin/env python3

import argparse
import json
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# 1. Arguments
# --------------------------------------------------

parser = argparse.ArgumentParser(
    description="Compare typing latency across experiments."
)

parser.add_argument(
    "experience",
    nargs="?",
    default=None,
    help="Experiment number, ID, or participant name"
)

parser.add_argument(
    "--file",
    default="data.json",
    help="JSON file containing experiments"
)

parser.add_argument(
    "--window",
    type=int,
    default=10,
    help="Moving average window (default: 10)"
)

args = parser.parse_args()

if args.window < 1:
    parser.error("--window must be at least 1.")


# --------------------------------------------------
# 2. Load experiments
# --------------------------------------------------

file_path = Path(args.file)

if not file_path.exists():
    parser.error(f"File not found: {file_path}")

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

trials = data["trials"]

if not trials:
    parser.error("No experiments found in the JSON file.")


# --------------------------------------------------
# 3. Display available experiments
# --------------------------------------------------

def afficher_experiences(trials):

    print("\n" + "=" * 85)
    print(f" AVAILABLE EXPERIMENTS: {len(trials)} total")
    print("=" * 85)

    for i, trial in enumerate(trials, start=1):

        participant = trial.get("participant", "Unknown")
        layout = trial.get("layout", "Unknown")
        part = trial.get("part", "?")
        title = trial.get("title", "Untitled")

        print(
            f"{i:3}. "
            f"{participant} | "
            f"{layout} | "
            f"Part {part} | "
            f"{title}"
        )

    print("=" * 85)


# --------------------------------------------------
# 4. Interactive selection: up to 3 experiments
# --------------------------------------------------

def demander_numero(message, trials, facultatif=False, exclus=None):

    exclus = exclus or set()

    while True:

        try:
            choix = input(message).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSelection cancelled.")
            raise SystemExit(0)

        if facultatif and choix == "":
            return None

        if choix.isdigit():

            index = int(choix) - 1

            if 0 <= index < len(trials):

                if index in exclus:
                    print("Experiment already selected.")
                    continue

                return index

        print("Invalid experiment number. Try again.")


def choisir_experiences(trials):

    afficher_experiences(trials)

    indices = []

    for i in range(3):

        index = demander_numero(
            f"\nExperiment {i + 1}"
            + (" (Enter to skip): " if i else ": "),
            trials,
            facultatif=(i > 0),
            exclus=set(indices)
        )

        if index is None:
            break

        indices.append(index)

    return [trials[i] for i in indices]


# --------------------------------------------------
# 5. Select experiments
# --------------------------------------------------

if args.experience is None:

    selected_trials = choisir_experiences(trials)

elif args.experience.isdigit():

    index = int(args.experience) - 1

    if not 0 <= index < len(trials):
        parser.error("Invalid experiment number.")

    selected_trials = [trials[index]]

else:

    selected_trials = [
        trial
        for trial in trials
        if trial.get("id") == args.experience
        or str(trial.get("participant", "")).lower()
        == args.experience.lower()
    ]

if not selected_trials:
    parser.error("No matching experiments found.")


# --------------------------------------------------
# 6. Normalize text
# --------------------------------------------------

def normalize_text(text):

    text = unicodedata.normalize("NFC", text)

    text = text.replace("’", "'")
    text = text.replace("‘", "'")
    text = text.replace("\u00a0", " ")
    text = text.replace("\u202f", " ")
    text = text.replace("…", "...")

    return text


def correct_prefix(value, target):
    """
    Return the number of consecutive correct characters
    from the beginning of the target text.
    """

    value = normalize_text(value)
    target = normalize_text(target)

    n = 0

    for a, b in zip(value, target):

        if a != b:
            break

        n += 1

    return n


# --------------------------------------------------
# 7. Extract correct text progress
# --------------------------------------------------

def extraire_progression(trial):
    """
    Only retain new correct progress in the target text.

    X = correct character position
    Y = timestamp (ms)

    Errors and corrections do not advance X.
    Their elapsed time is included in the latency
    before the next correct progress.
    """

    target = trial.get("target", "")
    events = trial.get("events", [])

    positions = []
    timestamps = []

    max_progress = 0

    for event in events:

        if event.get("type") != "input":
            continue

        at_ms = event.get("atMs")

        if not isinstance(at_ms, (int, float)):
            continue

        if not np.isfinite(at_ms):
            continue

        value = event.get("value", "")

        if not isinstance(value, str):
            continue

        progress = correct_prefix(value, target)

        if progress > max_progress:

            for p in range(max_progress + 1, progress + 1):

                positions.append(p)
                timestamps.append(float(at_ms))

            max_progress = progress

    return (
        np.array(positions, dtype=int),
        np.array(timestamps, dtype=float)
    )


# --------------------------------------------------
# 8. Calculate latency
# --------------------------------------------------

def calculer_latences(positions, timestamps, window):
    """
    Calculate the latency between successive
    advances in correct text progress.

    Errors and corrections are included in elapsed time.
    """

    if len(timestamps) < 2:
        return np.array([]), np.array([])

    raw_latencies = np.diff(timestamps)

    x = positions[1:]

    if len(raw_latencies) < window:
        return np.array([]), np.array([])

    kernel = np.ones(window) / window

    smoothed = np.convolve(
        raw_latencies,
        kernel,
        mode="valid"
    )

    x_smoothed = x[window - 1:]

    return x_smoothed, smoothed


# --------------------------------------------------
# 9. Plot experiments
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(15, 7))

plotted = 0

for trial in selected_trials:

    participant = trial.get("participant", "Unknown")
    layout = trial.get("layout", "Unknown")
    part = trial.get("part", "?")
    title = trial.get("title", "Untitled")

    positions, timestamps = extraire_progression(trial)

    x, latency = calculer_latences(
        positions,
        timestamps,
        args.window
    )

    if len(latency) == 0:

        print(
            f"Not enough correct progress for "
            f"{participant} | {layout} | {title}"
        )

        continue

    label = (
        f"{participant} | {layout} | "
        f"Part {part} | {title}"
    )

    ax.plot(
        x,
        latency,
        linewidth=2,
        label=label
    )

    plotted += 1

    raw_latencies = np.diff(timestamps)

    print(f"\nExperiment: {label}")
    print(f"Correct characters reached: {len(positions)}")
    print(f"Mean progress latency: {np.mean(raw_latencies):.1f} ms")
    print(f"Median progress latency: {np.median(raw_latencies):.1f} ms")


# --------------------------------------------------
# 10. Graph configuration
# --------------------------------------------------

if plotted == 0:

    print("\nNo curves to display.")
    plt.close()

else:

    title = (
        "Typing Latency"
        if plotted == 1
        else "Typing Latency Comparison"
    )

    ax.set_title(
        f"{title}\n"
        f"Moving average over {args.window} intervals",
        fontsize=15
    )

    ax.set_xlabel(
        "Correct text progress (character position)",
        fontsize=12
    )

    ax.set_ylabel(
        "Typing latency (ms)",
        fontsize=12
    )

    ax.set_xlim(0, 300)

    ax.grid(True, alpha=0.3)

    ax.legend(
        loc="best",
        fontsize=9
    )

    plt.tight_layout()
    plt.show()

