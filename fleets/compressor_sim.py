"""Simulated industrial compressor fleet, in the form a real fleet's telematics export would have: one row per
machine per operating day, named columns, the sensors CS1's brief lists (vibration, temperature, motor
current, pressure, RPM). It exists to show onboarding a new machine type, never as evidence of accuracy.

Each machine runs at one of three duty levels (load and speed set-points) under varying ambient temperature,
has its own manufacturing offsets, and fails by one of two modes:
- bearing wear: vibration and bearing temperature climb, current rises slightly;
- valve leakage: discharge pressure and airflow fall while current and oil temperature rise.
Damage starts at a random point of life and accelerates to failure. The inlet filter fouls between routine
filter changes, a trend unrelated to failure. Readings carry noise, ~1% gaps and rare spikes.

    python fleets/compressor_sim.py --out fleets/compressor_data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SETTINGS = ["load_pct", "ambient_c", "speed_setpoint_rpm"]
SENSORS = ["vibration_rms_mm_s", "bearing_temp_c", "motor_current_a", "discharge_pressure_bar", "rpm",
           "oil_temp_c", "airflow_m3_min", "power_kw", "inlet_filter_dp_mbar"]
DUTY = [(40, 2400), (70, 2950), (100, 3550)]  # load %, speed set-point (rpm)


def machine(unit, rng, cycles=None):
    """One machine's life; `cycles` truncates it (test machines stop before failure)."""
    life = int(rng.integers(140, 360))
    mode = rng.choice(["bearing", "valve"], p=[0.55, 0.45])
    onset = rng.uniform(0.25, 0.6) * life
    offset = rng.normal(0, 1, len(SENSORS))  # manufacturing spread, in sensor noise units
    n = life if cycles is None else min(cycles, life)
    t = np.arange(1, n + 1)
    duty = rng.integers(0, 3, n)
    duty = np.where(rng.random(n) < 0.85, np.repeat(duty[:1], n), duty)  # mostly one duty, some switching
    load, speed = np.array(DUTY)[duty].T
    ambient = 22 + 9 * np.sin(2 * np.pi * (t + unit * 17) / 180) + rng.normal(0, 2, n)
    damage = np.clip((t - onset) / (life - onset), 0, None) ** 2.2  # 0 while healthy, 1 at failure
    bearing, valve = (damage, 0 * damage) if mode == "bearing" else (0 * damage, damage)
    lf = load / 100
    changes = np.cumsum(rng.integers(50, 81, n // 50 + 2))  # days of filter replacement
    fouling = t - np.concatenate([[0], changes])[np.searchsorted(changes, t, side="right")]  # days since last change
    noise = rng.normal(0, 1, (n, len(SENSORS)))
    data = {
        "vibration_rms_mm_s": 2.2 + 1.3 * lf + 0.15 * offset[0] + 6.0 * bearing + 0.8 * valve + 0.12 * noise[:, 0],
        "bearing_temp_c": 48 + 14 * lf + 0.35 * ambient + 0.8 * offset[1] + 18 * bearing + 0.6 * noise[:, 1],
        "motor_current_a": 85 + 95 * lf + 1.5 * offset[2] + 9 * bearing + 22 * valve + 1.2 * noise[:, 2],
        "discharge_pressure_bar": 6.2 + 2.4 * lf + 0.06 * offset[3] - 1.6 * valve + 0.05 * noise[:, 3],
        "rpm": speed + 8 * offset[4] - 25 * bearing + 6 * noise[:, 4],
        "oil_temp_c": 55 + 12 * lf + 0.3 * ambient + 0.7 * offset[5] + 5 * bearing + 11 * valve + 0.5 * noise[:, 5],
        "airflow_m3_min": 18 + 14 * lf + 0.2 * offset[6] - 5.5 * valve + 0.25 * noise[:, 6],
        "power_kw": 55 + 70 * lf + 1.0 * offset[7] + 7 * bearing + 15 * valve + 0.9 * noise[:, 7],
        # filter fouling: rises between filter changes (every 50-80 days) and has nothing to do with failure
        "inlet_filter_dp_mbar": 12 + 6 * lf + 0.5 * offset[8] + 0.12 * fouling + 0.4 * noise[:, 8],
    }
    df = pd.DataFrame({"unit": unit, "cycle": t, "load_pct": load, "ambient_c": ambient.round(2),
                       "speed_setpoint_rpm": speed, **{k: v.round(3) for k, v in data.items()}})
    values = df[SENSORS].to_numpy(copy=True)
    values[rng.random(values.shape) < 0.01] = np.nan                       # dropped readings
    spikes = rng.random(values.shape) < 0.002
    values[spikes] = values[spikes] * rng.choice([0.5, 1.6], spikes.sum())   # glitches
    df[SENSORS] = values
    return df, life, mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("compressor_data")))
    ap.add_argument("--train", type=int, default=160)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, modes = [], []
    for u in range(1, args.train + 1):
        df, _, mode = machine(u, rng)
        train.append(df)
        modes.append({"set": "train", "unit": u, "failure_mode": mode})
    test, truth = [], []
    for u in range(1, args.test + 1):
        full, life, mode = machine(u, rng)
        modes.append({"set": "test", "unit": u, "failure_mode": mode})
        stop = int(rng.uniform(0.35, 0.97) * life)  # the export ends somewhere before failure
        test.append(full[full["cycle"] <= stop])
        truth.append({"unit": u, "rul": life - stop})
    pd.concat(train).to_csv(out / "compressors_train.csv", index=False)
    pd.concat(test).to_csv(out / "compressors_test.csv", index=False)
    pd.DataFrame(truth).to_csv(out / "compressors_rul.csv", index=False)
    # ground truth no real fleet export carries: only for checking the unsupervised fault fingerprint
    pd.DataFrame(modes).to_csv(out / "compressors_true_failure_modes.csv", index=False)
    print(f"wrote {out}: {args.train} machines run to failure, {args.test} still running (with true RUL)")


if __name__ == "__main__":
    main()
