import argparse
import csv
import glob
import os

import numpy as np


def load_runs(log_dir):
    runs = {}
    for path in glob.glob(os.path.join(log_dir, "phase2_*.csv")):
        name = os.path.basename(path)
        if not name.startswith("phase2_"):
            continue
        trimmed = name[len("phase2_"):]
        base, _ = trimmed.rsplit("_", 1)
        if "_" not in base:
            continue
        mode_part, objective = base.rsplit("_", 1)
        key = (mode_part, objective)
        data = np.genfromtxt(path, delimiter=",", names=True)
        runs.setdefault(key, []).append({"path": path, "data": data})
    return runs


def bin_curves(curves, bin_size, field):
    binned = []
    for data in curves:
        steps = data["env_steps"]
        values = data[field]
        max_step = int(steps.max()) if len(steps) else 0
        bins = np.arange(0, max_step + bin_size, bin_size)
        if len(bins) < 2:
            continue
        bin_ids = np.digitize(steps, bins) - 1
        mean_vals = []
        bin_centers = []
        for i in range(len(bins) - 1):
            mask = bin_ids == i
            if not np.any(mask):
                continue
            mean_vals.append(np.mean(values[mask]))
            bin_centers.append((bins[i] + bins[i + 1]) / 2.0)
        binned.append((np.array(bin_centers), np.array(mean_vals)))
    return binned


def aggregate(binned):
    if not binned:
        return None
    min_len = min(len(x[0]) for x in binned)
    xs = np.stack([x[0][:min_len] for x in binned], axis=0)
    ys = np.stack([x[1][:min_len] for x in binned], axis=0)
    return xs[0], ys.mean(axis=0), ys.std(axis=0)


def plot_results(runs, out_dir, bin_size):
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    for (mode, objective), curves in runs.items():
        data_list = [entry["data"] for entry in curves]
        agg_reward = aggregate(bin_curves(data_list, bin_size, "avg_reward"))
        if agg_reward is not None:
            xs, mean, std = agg_reward
            plt.figure(figsize=(7, 4))
            plt.plot(xs, mean, label=f"{mode}-{objective}")
            plt.fill_between(xs, mean - std, mean + std, alpha=0.2)
            plt.xlabel("Env steps (primitive ticks)")
            plt.ylabel("Avg reward per tick")
            plt.title(f"Phase 2 Reward: {mode} / {objective}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"phase2_{mode}_{objective}_reward.png"))
            plt.close()

        agg_hit = aggregate(bin_curves(data_list, bin_size, "hit_rate"))
        if agg_hit is not None:
            xs, mean, std = agg_hit
            plt.figure(figsize=(7, 4))
            plt.plot(xs, mean, label=f"{mode}-{objective}")
            plt.fill_between(xs, mean - std, mean + std, alpha=0.2)
            plt.xlabel("Env steps (primitive ticks)")
            plt.ylabel("Hit rate per tick")
            plt.title(f"Phase 2 Hit Rate: {mode} / {objective}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"phase2_{mode}_{objective}_hits.png"))
            plt.close()


def _as_rows(data):
    if data is None:
        return []
    return np.atleast_1d(data)


def write_tables(runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    all_path = os.path.join(out_dir, "phase2_all_runs.csv")
    with open(all_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "mode",
            "objective",
            "run_id",
            "env_steps",
            "avg_reward",
            "hit_rate",
            "avg_option_duration",
            "rho",
        ])

        for (mode, objective), entries in runs.items():
            for entry in entries:
                data = entry["data"]
                run_id = os.path.splitext(os.path.basename(entry["path"]))[0]
                for row in _as_rows(data):
                    names = row.dtype.names or []
                    env_steps = row["env_steps"] if "env_steps" in names else ""
                    avg_reward = row["avg_reward"] if "avg_reward" in names else ""
                    hit_rate = row["hit_rate"] if "hit_rate" in names else ""
                    avg_dur = row["avg_option_duration"] if "avg_option_duration" in names else ""
                    rho = row["rho"] if "rho" in names else ""
                    writer.writerow([mode, objective, run_id, env_steps, avg_reward, hit_rate, avg_dur, rho])

    summary_path = os.path.join(out_dir, "phase2_summary.csv")
    with open(summary_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "mode",
            "objective",
            "runs",
            "rows",
            "env_steps_max",
            "avg_reward_mean",
            "avg_reward_std",
            "hit_rate_mean",
            "hit_rate_std",
            "avg_duration_mean",
            "rho_mean",
        ])

        for (mode, objective), entries in runs.items():
            all_rewards = []
            all_hits = []
            all_steps = []
            all_durations = []
            all_rho = []

            for entry in entries:
                data = entry["data"]
                rows = _as_rows(data)
                if len(rows) == 0:
                    continue
                names = rows.dtype.names or []
                if "avg_reward" in names:
                    all_rewards.append(rows["avg_reward"])
                if "hit_rate" in names:
                    all_hits.append(rows["hit_rate"])
                if "env_steps" in names:
                    all_steps.append(rows["env_steps"])
                if "avg_option_duration" in names:
                    all_durations.append(rows["avg_option_duration"])
                if "rho" in names:
                    all_rho.append(rows["rho"])

            if not all_rewards:
                continue

            rewards = np.concatenate(all_rewards, axis=0)
            hits = np.concatenate(all_hits, axis=0) if all_hits else np.array([0.0])
            steps = np.concatenate(all_steps, axis=0) if all_steps else np.array([0.0])
            durations = np.concatenate(all_durations, axis=0) if all_durations else None
            rho = np.concatenate(all_rho, axis=0) if all_rho else None

            writer.writerow([
                mode,
                objective,
                len(entries),
                len(rewards),
                float(np.max(steps)) if len(steps) else 0.0,
                float(np.mean(rewards)),
                float(np.std(rewards)),
                float(np.mean(hits)),
                float(np.std(hits)),
                float(np.mean(durations)) if durations is not None else "",
                float(np.mean(rho)) if rho is not None else "",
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
        raise SystemExit("No logs found. Run train_phase2.py first.")

    all_path, summary_path = write_tables(runs, args.out_dir)
    plot_results(runs, args.out_dir, args.bin_size)
    print(f"Saved plots to {args.out_dir}")
    print(f"Saved combined run table to {all_path}")
    print(f"Saved summary table to {summary_path}")


if __name__ == "__main__":
    main()
