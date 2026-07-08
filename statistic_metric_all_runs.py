import json
import numpy as np
import pandas as pd
from scipy.stats import t

# =====================================================
# ALTERE APENAS ESTES CAMINHOS
# =====================================================

json_files = [
    r"qwen_3b.json",
    r"qwen2.5_3bdois.json",
    r"qwen2.5_3btres.json",
    r"qwen2.5_3bquatro.json",
    r"qwen2.5_3bcinco.json",
]

# =====================================================

CATEGORY_NAMES = {
    "category_1": "Multi Hop",
    "category_2": "Temporal",
    "category_3": "Open Domain",
    "category_4": "Single Hop",
    "category_5": "Adversarial",
    "overall": "Overall",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


runs = [load_json(p) for p in json_files]

metrics = {}

# Overall
metrics["Overall"] = {
    "f1": [],
    "bleu1": []
}

# Categorias
for name in CATEGORY_NAMES:
    if name == "overall":
        continue

    metrics[CATEGORY_NAMES[name]] = {
        "f1": [],
        "bleu1": []
    }


# =====================================================
# Coleta os MEAN de cada execução
# =====================================================

for run in runs:

    overall = run["aggregate_metrics"]["overall"]

    metrics["Overall"]["f1"].append(
        overall["f1"]["mean"]
    )

    metrics["Overall"]["bleu1"].append(
        overall["bleu1"]["mean"]
    )

    for cat_key, cat_name in CATEGORY_NAMES.items():

        if cat_key == "overall":
            continue

        cat = run["aggregate_metrics"][cat_key]

        metrics[cat_name]["f1"].append(
            cat["f1"]["mean"]
        )

        metrics[cat_name]["bleu1"].append(
            cat["bleu1"]["mean"]
        )


# =====================================================
# Estatísticas
# =====================================================

rows = []

for category, values in metrics.items():

    row = {
        "Category": category
    }

    for metric in ["f1", "bleu1"]:

        x = np.array(values[metric])

        mean = np.mean(x)

        std = np.std(x, ddof=1)

        sem = std / np.sqrt(len(x))

        t_value = t.ppf(0.975, df=len(x)-1)

        margin = t_value * sem

        ci_low = mean - margin
        ci_high = mean + margin

        row[f"{metric}_mean"] = mean
        row[f"{metric}_std"] = std
        row[f"{metric}_sem"] = sem
        row[f"{metric}_ci_low"] = ci_low
        row[f"{metric}_ci_high"] = ci_high

    rows.append(row)

df = pd.DataFrame(rows)

# =====================================================
# Tabela principal
# =====================================================

table = pd.DataFrame()

table["Category"] = df["Category"]

table["F1"] = df.apply(
    lambda r: f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}",
    axis=1
)

table["BLEU-1"] = df.apply(
    lambda r: f"{r['bleu1_mean']:.4f} ± {r['bleu1_std']:.4f}",
    axis=1
)

print("\n==============================")
print("Tabela principal")
print("==============================\n")

print(table.to_string(index=False))

# =====================================================
# Estatísticas completas
# =====================================================

print("\n==============================")
print("Estatísticas completas")
print("==============================\n")

for _, row in df.iterrows():

    print(f"\n{row['Category']}")

    print("F1")
    print(f" Mean : {row['f1_mean']:.6f}")
    print(f" Std  : {row['f1_std']:.6f}")
    print(f" SEM  : {row['f1_sem']:.6f}")
    print(
        f" 95% CI : [{row['f1_ci_low']:.6f}, {row['f1_ci_high']:.6f}]"
    )

    print()

    print("BLEU-1")
    print(f" Mean : {row['bleu1_mean']:.6f}")
    print(f" Std  : {row['bleu1_std']:.6f}")
    print(f" SEM  : {row['bleu1_sem']:.6f}")
    print(
        f" 95% CI : [{row['bleu1_ci_low']:.6f}, {row['bleu1_ci_high']:.6f}]"
    )


# =====================================================
# Salva CSV
# =====================================================

table.to_csv("table_results.csv", index=False)

df.to_csv("statistics_complete.csv", index=False)

print("\nArquivos salvos:")
print(" - table_results.csv")
print(" - statistics_complete.csv")