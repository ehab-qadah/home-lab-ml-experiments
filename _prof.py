
import pandas as pd, json
R="/app/datasets/transactions-fraud/raw"
# header + a sample of the big file (never load 1.26GB to look at columns)
cols = pd.read_csv(f"{R}/transactions_data.csv", nrows=5)
print("TXN COLUMNS:", list(cols.columns))
print(cols.head(3).to_string()[:900])
cards = pd.read_csv(f"{R}/cards_data.csv")
users = pd.read_csv(f"{R}/users_data.csv")
print("\nCARDS:", cards.shape, list(cards.columns))
print("USERS:", users.shape, list(users.columns))
print("\nUSERS sample:\n", users.head(2).to_string()[:700])
lab = json.load(open(f"{R}/train_fraud_labels.json"))
print("\nLABELS type:", type(lab), "keys:", list(lab)[:3] if isinstance(lab, dict) else len(lab))
inner = lab.get("target") if isinstance(lab, dict) and "target" in lab else lab
if isinstance(inner, dict):
    print("label entries:", len(inner), "sample:", list(inner.items())[:3])
    from collections import Counter
    print("value counts:", Counter(inner.values()))
mcc = json.load(open(f"{R}/mcc_codes.json"))
print("\nMCC:", mcc if not isinstance(mcc, dict) else list(mcc.items())[:3])
