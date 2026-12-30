"""Generate synthetic login logs and payments (with known attacks) to test the rules.

Usage:
    python -m src.synthetic
"""
import numpy as np
import pandas as pd

from src.config import DATA_SAMPLE, RANDOM_STATE


def make_logins(n_users=200, days=7, n_attacks=15, seed=RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01")
    rows = []
    devices = {u: f"dev_{u}_{rng.integers(1, 3)}" for u in range(n_users)}
    for u in range(n_users):
        for t in np.sort(rng.uniform(0, days * 86400, rng.integers(5, 15))):
            ts = start + pd.Timedelta(seconds=float(t))
            ok = rng.random() > 0.05  # occasional typo
            rows.append((u, ts, ok, devices[u], 0))
    # Account takeovers: 5-8 failures in a few minutes, then success from a new device
    for u in rng.choice(n_users, n_attacks, replace=False):
        t0 = start + pd.Timedelta(seconds=float(rng.uniform(0, days * 86400)))
        for k in range(int(rng.integers(5, 9))):
            rows.append((u, t0 + pd.Timedelta(seconds=30 * k), False, f"attacker_{u}", 1))
        rows.append((u, t0 + pd.Timedelta(minutes=5), True, f"attacker_{u}", 1))
    df = pd.DataFrame(rows, columns=["user_id", "timestamp", "success", "device_id", "is_attack"])
    return df.sort_values("timestamp").reset_index(drop=True)


def make_payments(n_users=200, days=7, n_attacks=15, seed=RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01")
    rows = []
    for u in range(n_users):
        for t in np.sort(rng.uniform(0, days * 86400, rng.integers(5, 20))):
            old = float(rng.uniform(500, 20000))
            amt = float(min(rng.lognormal(4.5, 1.0), old * 0.5))
            rows.append((u, start + pd.Timedelta(seconds=float(t)), round(amt, 2), round(old, 2), round(old - amt, 2), 0))
    for u in rng.choice(n_users, n_attacks, replace=False):
        t0 = start + pd.Timedelta(seconds=float(rng.uniform(0, days * 86400)))
        if rng.random() < 0.5:  # burst of rapid transactions
            for k in range(int(rng.integers(5, 9))):
                rows.append((u, t0 + pd.Timedelta(seconds=8 * k), round(float(rng.uniform(100, 400)), 2), 5000.0, 4800.0, 1))
        else:  # large transfer draining the account
            amt = float(rng.uniform(30000, 80000))
            rows.append((u, t0, round(amt, 2), round(amt, 2), 0.0, 1))
    df = pd.DataFrame(rows, columns=["user_id", "timestamp", "amount", "oldbalanceOrg", "newbalanceOrig", "is_attack"])
    return df.sort_values("timestamp").reset_index(drop=True)


def main() -> None:
    DATA_SAMPLE.mkdir(parents=True, exist_ok=True)
    logins, payments = make_logins(), make_payments()
    logins.to_csv(DATA_SAMPLE / "login_logs_synthetic.csv", index=False)
    payments.to_csv(DATA_SAMPLE / "payments_synthetic.csv", index=False)
    print(f"login_logs_synthetic.csv: {len(logins):,} rows, {int(logins.is_attack.sum())} attack rows")
    print(f"payments_synthetic.csv:   {len(payments):,} rows, {int(payments.is_attack.sum())} attack rows")


if __name__ == "__main__":
    main()
