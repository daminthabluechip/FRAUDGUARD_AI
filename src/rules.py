"""Rule-based suspicious activity detection (future-extension modules).

Each rule returns a boolean Series (True = rule fired). `apply_rules` combines rules
into a Rule_Score (0-100) and reuses the same Low/Medium/High levels as the ML model.

Expected columns
    login logs : user_id, timestamp, success (bool), device_id
    payments   : user_id, timestamp, amount  [oldbalanceOrg, newbalanceOrig optional]
"""
import pandas as pd

from src.risk import risk_level

# (rule name, points). Points add up and are capped at 100.
ATO_RULES = {"failed_login_burst": 40, "success_after_failures": 40, "new_device_login": 30}
PAYMENT_RULES = {"high_amount": 50, "rapid_transactions": 40, "balance_drain": 30}


def _prepare(df: pd.DataFrame, time_col: str = "timestamp") -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    return out.sort_values(time_col, kind="stable")


def _rolling_count(df, user_col, time_col, flag, window, closed):
    """Per-user count of `flag` rows inside a trailing time window."""
    counts = pd.Series(0, index=df.index, dtype=float)
    for _, g in df.groupby(user_col):
        s = g.set_index(time_col)[flag].astype(float).rolling(window, closed=closed).sum()
        counts.loc[g.index] = s.to_numpy()
    return counts.fillna(0)


# ---- Account takeover rules -------------------------------------------------
def failed_login_burst(logins, max_failures=5, window="10min", user_col="user_id", time_col="timestamp"):
    """Failed login that is the Nth+ failure for a user within `window`."""
    df = _prepare(logins, time_col)
    df["_fail"] = ~df["success"].astype(bool)
    n = _rolling_count(df, user_col, time_col, "_fail", window, closed="right")
    return ((n >= max_failures) & df["_fail"]).reindex(logins.index, fill_value=False)


def success_after_failures(logins, min_failures=3, window="10min", user_col="user_id", time_col="timestamp"):
    """Successful login right after `min_failures`+ failures (password guessed)."""
    df = _prepare(logins, time_col)
    df["_fail"] = ~df["success"].astype(bool)
    n = _rolling_count(df, user_col, time_col, "_fail", window, closed="left")
    return ((n >= min_failures) & ~df["_fail"]).reindex(logins.index, fill_value=False)


def new_device_login(logins, user_col="user_id", device_col="device_id", time_col="timestamp"):
    """Successful login from a device the user has not used before (not their first login)."""
    df = _prepare(logins, time_col)
    ok = df[df["success"].astype(bool)]
    first_seen = ~ok.duplicated([user_col, device_col])
    has_history = ok.groupby(user_col).cumcount() > 0
    flag = pd.Series(False, index=df.index)
    flag.loc[ok.index] = (first_seen & has_history).to_numpy()
    return flag.reindex(logins.index)


# ---- Payment / suspicious activity rules -------------------------------------
def high_amount(payments, threshold=None, quantile=0.99, amount_col="amount"):
    """Amount above a fixed threshold, or above the given quantile when no threshold is set."""
    limit = threshold if threshold is not None else payments[amount_col].quantile(quantile)
    return payments[amount_col] >= limit


def rapid_transactions(payments, max_tx=5, window="1min", user_col="user_id", time_col="timestamp"):
    """User makes `max_tx`+ transactions within `window` (this row included)."""
    df = _prepare(payments, time_col)
    df["_one"] = 1
    n = _rolling_count(df, user_col, time_col, "_one", window, closed="right")
    return (n >= max_tx).reindex(payments.index, fill_value=False)


def balance_drain(payments, amount_col="amount", old_col="oldbalanceOrg", new_col="newbalanceOrig"):
    """Transfer empties the sender's account (PaySim-style data). Needs balance columns."""
    if old_col not in payments or new_col not in payments:
        return pd.Series(False, index=payments.index)
    return (payments[old_col] > 0) & (payments[new_col] == 0) & (payments[amount_col] >= payments[old_col])


# ---- Combine -----------------------------------------------------------------
def apply_rules(df: pd.DataFrame, fired: dict[str, pd.Series], points: dict[str, int]) -> pd.DataFrame:
    """Add Rule_Flags, Rule_Score (0-100) and Rule_Risk_Level to a copy of `df`."""
    out = df.copy()
    score = pd.Series(0, index=df.index)
    flags = pd.Series("", index=df.index)
    for name, mask in fired.items():
        mask = mask.reindex(df.index, fill_value=False).astype(bool)
        score = score + mask * points[name]
        flags = flags.where(~mask, flags + name + ";")
    out["Rule_Flags"] = flags.str.rstrip(";")
    out["Rule_Score"] = score.clip(upper=100)
    out["Rule_Risk_Level"] = risk_level(out["Rule_Score"]).values
    return out


def detect_account_takeover(logins: pd.DataFrame) -> pd.DataFrame:
    fired = {
        "failed_login_burst": failed_login_burst(logins),
        "success_after_failures": success_after_failures(logins),
        "new_device_login": new_device_login(logins),
    }
    return apply_rules(logins, fired, ATO_RULES)


def detect_transaction_rules(df: pd.DataFrame, amount_threshold: float = 2000.0) -> pd.DataFrame:
    """Rules that can run next to the ML model on credit card data (columns `Amount`, optionally `user_id` + `timestamp`)."""
    fired = {"high_amount": high_amount(df, threshold=amount_threshold, amount_col="Amount")}
    if {"user_id", "timestamp"} <= set(df.columns):
        fired["rapid_transactions"] = rapid_transactions(df)
    return apply_rules(df, fired, PAYMENT_RULES)


def detect_payment_fraud(payments: pd.DataFrame, amount_threshold=None) -> pd.DataFrame:
    fired = {
        "high_amount": high_amount(payments, threshold=amount_threshold),
        "rapid_transactions": rapid_transactions(payments),
        "balance_drain": balance_drain(payments),
    }
    return apply_rules(payments, fired, PAYMENT_RULES)
