"""
generate_fraud_dataset.py

Generates a synthetic transaction-level dataset for training a fraud
detection model (e.g. XGBoost). The fraud label is not random noise —
it is driven by a weighted-risk-score logic so that the resulting
dataset contains learnable patterns (useful for a real model demo),
while still including realistic noise so it isn't trivially separable.

Columns:
    Transaction_ID   : unique transaction identifier (string)
    Amount_USD       : transaction amount in USD (float)
    Transaction_Type : Bank Transfer | Payment | Withdraw | Deposit
    Location         : Domestic | International | High-Risk Country
    User_ID          : synthetic user identifier (string)
    Device_Type      : Mobile | Desktop | Tablet | Unknown Device
    Time_of_Day      : Business Hours | Evening | Late Night
    IP_Address       : synthetic IPv4 address (string)
    Is_Fraud         : 0 (legit) / 1 (fraud) target label

Usage:
    python generate_fraud_dataset.py --rows 100000 --seed 42 --out fraud_dataset.csv
"""

import argparse
import numpy as np
import pandas as pd


def generate_ip_addresses(n, rng, high_risk_mask):
    """
    Generate synthetic IPv4 addresses.
    High-risk-flagged rows get IPs sampled from a small pool of "known bad"
    first octets, giving the model a learnable IP-based signal, while the
    rest are drawn from a broad, mostly-benign octet range.
    """
    high_risk_octets = np.array([5, 31, 41, 45, 77, 91, 103, 185, 194])
    normal_first = rng.integers(1, 224, size=n)
    normal_first[high_risk_mask] = rng.choice(high_risk_octets, size=high_risk_mask.sum())

    second = rng.integers(0, 256, size=n)
    third = rng.integers(0, 256, size=n)
    fourth = rng.integers(1, 255, size=n)

    ips = [f"{a}.{b}.{c}.{d}" for a, b, c, d in zip(normal_first, second, third, fourth)]
    return ips


def generate_dataset(n_rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- Categorical field definitions & base (prior) probabilities ----
    transaction_types = ["Bank Transfer", "Payment", "Withdraw", "Deposit"]
    transaction_type_probs = [0.30, 0.40, 0.20, 0.10]

    locations = ["Domestic", "International", "High-Risk Country"]
    location_probs = [0.75, 0.20, 0.05]

    device_types = ["Mobile", "Desktop", "Tablet", "Unknown Device"]
    device_type_probs = [0.50, 0.35, 0.10, 0.05]

    times_of_day = ["Business Hours", "Evening", "Late Night"]
    time_of_day_probs = [0.55, 0.30, 0.15]

    # ---- Generate raw categorical columns ----
    transaction_type = rng.choice(transaction_types, size=n_rows, p=transaction_type_probs)
    location = rng.choice(locations, size=n_rows, p=location_probs)
    device_type = rng.choice(device_types, size=n_rows, p=device_type_probs)
    time_of_day = rng.choice(times_of_day, size=n_rows, p=time_of_day_probs)

    # ---- Transaction amount ----
    # Lognormal base spend, with Withdraw/Bank Transfer skewing higher.
    base_amount = rng.lognormal(mean=4.2, sigma=1.1, size=n_rows)
    type_multiplier = np.select(
        [
            transaction_type == "Withdraw",
            transaction_type == "Bank Transfer",
            transaction_type == "Payment",
            transaction_type == "Deposit",
        ],
        [1.3, 1.6, 0.8, 1.0],
    )
    amount = np.round(base_amount * type_multiplier, 2)
    amount = np.clip(amount, 1.00, 50000.00)

    # ---- User IDs ----
    # Simulate a realistic user base smaller than the transaction count,
    # so some users appear multiple times (as in real transaction logs).
    n_users = max(1000, n_rows // 8)
    user_ids = rng.integers(100000, 100000 + n_users, size=n_rows)
    user_id = np.array([f"USR{u}" for u in user_ids])

    # ---- Transaction IDs ----
    transaction_id = np.array([f"TXN{100000000 + i}" for i in range(n_rows)])

    # ---- Risk score construction (drives fraud probability) ----
    risk_score = np.zeros(n_rows)

    risk_score += np.select(
        [location == "High-Risk Country", location == "International", location == "Domestic"],
        [3.0, 1.2, 0.0],
    )
    risk_score += np.select(
        [device_type == "Unknown Device", device_type == "Tablet",
         device_type == "Mobile", device_type == "Desktop"],
        [2.5, 0.3, 0.2, 0.0],
    )
    risk_score += np.select(
        [time_of_day == "Late Night", time_of_day == "Evening", time_of_day == "Business Hours"],
        [1.8, 0.4, 0.0],
    )
    risk_score += np.select(
        [transaction_type == "Withdraw", transaction_type == "Bank Transfer",
         transaction_type == "Payment", transaction_type == "Deposit"],
        [1.0, 0.8, 0.2, 0.0],
    )

    # Large amounts are riskier, using a smooth log-scaled contribution.
    risk_score += np.clip((np.log1p(amount) - 5) * 0.6, 0, 4)

    # Interaction effect: high-risk country + unknown device + late night
    # is a classic fraud combo -> extra boost.
    combo_mask = (
        (location == "High-Risk Country")
        & (device_type == "Unknown Device")
        & (time_of_day == "Late Night")
    )
    risk_score += combo_mask * 3.0

    # Add stochastic noise so risk isn't perfectly deterministic.
    risk_score += rng.normal(loc=0.0, scale=1.5, size=n_rows)

    # Convert risk score to a fraud probability via a logistic function,
    # calibrated so overall fraud rate lands around ~3-4% (realistic).
    logit = -6.2 + risk_score
    fraud_prob = 1 / (1 + np.exp(-logit))
    is_fraud = (rng.random(n_rows) < fraud_prob).astype(int)

    # ---- IP addresses (correlated with high-risk location) ----
    high_risk_mask = (location == "High-Risk Country") & (rng.random(n_rows) < 0.6)
    ip_address = generate_ip_addresses(n_rows, rng, high_risk_mask)

    df = pd.DataFrame({
        "Transaction_ID": transaction_id,
        "Amount_USD": amount,
        "Transaction_Type": transaction_type,
        "Location": location,
        "User_ID": user_id,
        "Device_Type": device_type,
        "Time_of_Day": time_of_day,
        "IP_Address": ip_address,
        "Is_Fraud": is_fraud,
    })

    # Shuffle rows so ordering doesn't leak generation structure.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic fraud detection dataset.")
    parser.add_argument("--rows", type=int, default=100000, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--out", type=str, default="fraud_dataset.csv", help="Output CSV file path.")
    args = parser.parse_args()

    df = generate_dataset(args.rows, args.seed)
    df.to_csv(args.out, index=False)

    fraud_rate = df["Is_Fraud"].mean() * 100
    print(f"Generated {len(df):,} rows -> {args.out}")
    print(f"Fraud rate: {fraud_rate:.2f}% ({df['Is_Fraud'].sum():,} fraud / {len(df):,} total)")
    print("\nSample rows:")
    print(df.head(5).to_string(index=False))
    print("\nClass balance:")
    print(df["Is_Fraud"].value_counts())


if __name__ == "__main__":
    main()
