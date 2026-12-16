import pandas as pd
import numpy as np

raw_logs = [
    {"user_id": 101, "plan": "free", "prompt": "  Объясни теорему Байеса  ", "tokens": 120, "latency_ms": 450.0},
    {"user_id": 102, "plan": "pro",  "prompt": "Напиши SQL-запрос",          "tokens": 340, "latency_ms": 820.0},
    {"user_id": 102, "plan": "pro",  "prompt": "Напиши SQL-запрос",          "tokens": 340, "latency_ms": 820.0},
    {"user_id": 103, "plan": "free", "prompt": None,                         "tokens": 0,   "latency_ms": None},
    {"user_id": 104, "plan": "pro",  "prompt": "Сравни LoRA и QLoRA",        "tokens": 510, "latency_ms": None},
    {"user_id": 105, "plan": "free", "prompt": "Что такое градиент?",        "tokens": 90,  "latency_ms": 390.0},
    {"user_id": 106, "plan": "pro",  "prompt": "   Разбери Self-Attention ", "tokens": 420, "latency_ms": 910.0},
]

df = pd.DataFrame(raw_logs)
print(df.dtypes)
print(np.sum(pd.isna(df), axis=0))

df = df.drop_duplicates()
df = df.dropna(subset=['prompt'])
print(df)

df['prompt'] = df['prompt'].str.strip()
print(df)
df['prompt_len'] = df['prompt'].str.len()
print(df)

df['latency_ms'] = df["latency_ms"].fillna(df['latency_ms'].median())
print(df)

df['generation_speed'] = df['tokens'] / df["latency_ms"] * 1000
print(df)

print(df.groupby('plan').agg({'user_id': 'count', 'tokens': 'mean', 'latency_ms': 'max'}))

print(df[(df['plan'] == 'pro') & (df['tokens'] > 350)].sort_values(by=['generation_speed'], ascending=False))

