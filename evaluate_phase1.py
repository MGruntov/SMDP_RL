import argparse
import csv
import glob
import os

import numpy as np


def load_runs(log_dir):
    runs = {}
    for path in glob.glob(os.path.join(log_dir, "phase1_*.csv")):
        name = os.path.basename(path)
        # phase1_{mode}_{timestamp}.csv (mode can contain underscores)
        if not name.startswith("phase1_"):
            continue
        trimmed = name[len("phase1_"):]
        mode_part, _ = trimmed.rsplit("_", 1)
        mode = mode_part
        data = np.genfromtxt(path, delimiter=",", names=True)
        runs.setdefault(mode, []).append({"path": path, "data": data})
    return runs


def bin_curves(curves, bin_size):
    binned = []
    for data in curves:
        steps = data["env_steps"]
        returns = data["episode_return"]
        max_step = int(steps.max()) if len(steps) else 0
        bins = np.arange(0, max_step + bin_size, bin_size)
        if len(bins) < 2:
            continue
        bin_ids = np.digitize(steps, bins) - 1
        mean_returns = []
        bin_centers = []
        for i in range(len(bins) - 1):
            mask = bin_ids == i
            if not np.any(mask):
                continue
            mean_returns.append(np.mean(returns[mask]))
            bin_centers.append((bins[i] + bins[i + 1]) / 2.0)
        binned.append((np.array(bin_centers), np.array(mean_returns)))
    return binned


def aggregate(binned):
    if not binned:
        return None
    # Align by smallest length for a simple mean.
    min_len = min(len(x[0]) for x in binned)
    xs = np.stack([x[0][:min_len] for x in binned], axis=0)
    ys = np.stack([x[1][:min_len] for x in binned], axis=0)
    return xs[0], ys.mean(axis=0), ys.std(axis=0)


def plot_results(runs, out_dir, bin_size):
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    for mode, curves in runs.items():
        data_list = [entry["data"] for entry in curves]
        binned = bin_curves(data_list, bin_size)
        agg = aggregate(binned)
        if agg is None:
            continue
        xs, mean, std = agg
        plt.figure(figsize=(7, 4))
        plt.plot(xs, mean, label=f"{mode} mean")
        plt.fill_between(xs, mean - std, mean + std, alpha=0.2)
        plt.xlabel("Env steps (primitive ticks)")
        plt.ylabel("Episode return")
        plt.title(f"Phase 1: {mode}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"phase1_{mode}_return.png"))
        plt.close()

    # Duration comparison for SMDP modes if available.
    for mode, curves in runs.items():
        if mode == "mdp":
            continue
        durations = []
        for entry in curves:
            data = entry["data"]
            if "avg_option_duration" in data.dtype.names:
                durations.append(data["avg_option_duration"])
        if not durations:
            continue
        durations = np.concatenate(durations, axis=0)
        plt.figure(figsize=(7, 4))
        plt.hist(durations, bins=30, alpha=0.8)
        plt.xlabel("Avg option duration (per episode)")
        plt.ylabel("Count")
        plt.title(f"Phase 1: {mode} duration stats")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"phase1_{mode}_duration.png"))
        plt.close()


def _as_rows(data):
    if data is None:
        return []
    return np.atleast_1d(data)


def write_tables(runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    all_path = os.path.join(out_dir, "phase1_all_runs.csv")
    with open(all_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "mode",
            "run_id",
            "env_steps",
            "episode_return",
            "episode_len",
            "avg_option_duration",
        ])

        for mode, entries in runs.items():
            for entry in entries:
                data = entry["data"]
                run_id = os.path.splitext(os.path.basename(entry["path"]))[0]
                for row in _as_rows(data):
                    names = row.dtype.names or []
                    env_steps = row["env_steps"] if "env_steps" in names else ""
                    ep_return = row["episode_return"] if "episode_return" in names else ""
                    ep_len = row["episode_len"] if "episode_len" in names else ""
                    avg_dur = row["avg_option_duration"] if "avg_option_duration" in names else ""
                    writer.writerow([mode, run_id, env_steps, ep_return, ep_len, avg_dur])

    summary_path = os.path.join(out_dir, "phase1_summary.csv")
    with open(summary_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "mode",
            "runs",
            "episodes",
            "env_steps_max",
            "return_mean",
            "return_std",
            "return_best",
            "return_last_mean",
            "avg_duration_mean",
        ])

        for mode, entries in runs.items():
            all_returns = []
            all_steps = []
            all_durations = []
            last_returns = []
            for entry in entries:
                data = entry["data"]
                rows = _as_rows(data)
                if len(rows) == 0:
                    continue
                names = rows.dtype.names or []
                if "episode_return" in names:
                    all_returns.append(rows["episode_return"])
                    last_returns.append(float(rows["episode_return"][-1]))
                if "env_steps" in names:
                    all_steps.append(rows["env_steps"])
                if "avg_option_duration" in names:
                    all_durations.append(rows["avg_option_duration"])

            if not all_returns:
                continue

            returns = np.concatenate(all_returns, axis=0)
            steps = np.concatenate(all_steps, axis=0) if all_steps else np.array([0])
            durations = np.concatenate(all_durations, axis=0) if all_durations else None

            writer.writerow([
                mode,
                len(entries),
                len(returns),
                float(np.max(steps)) if len(steps) else 0.0,
                float(np.mean(returns)),
                float(np.std(returns)),
                float(np.max(returns)),
                float(np.mean(last_returns)) if last_returns else "",
                float(np.mean(durations)) if durations is not None else "",
            ])

    return all_path, summary_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--out-dir", type=str, default="runs/plots")
    parser.add_argument("--bin-size", type=int, default=5000)
    args = parser.parse_args()

    runs = load_runs(args.log_dir)
    if not runs:
        raise SystemExit("No logs found. Run train_phase1.py first.")

    all_path, summary_path = write_tables(runs, args.out_dir)
    plot_results(runs, args.out_dir, args.bin_size)
    print(f"Saved plots to {args.out_dir}")
    print(f"Saved combined run table to {all_path}")
    print(f"Saved summary table to {summary_path}")


if __name__ == "__main__":
    main()
