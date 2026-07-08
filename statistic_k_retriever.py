import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

# =====================================================
# INFORME OS ARQUIVOS E O VALOR DE K
# =====================================================

experiments = [
    (10, "qwen_1.5b.json"),
    (20, "qwen2.5_1.5b20.json"),
]

# =====================================================

CATEGORY_MAP = {
    "category_1": "Multi Hop",
    "category_2": "Temporal",
    "category_3": "Open Domain",
    "category_4": "Single Hop",
    "category_5": "Adversarial",
}

TITLES = [
    "(a) Multi Hop",
    "(b) Temporal",
    "(c) Open Domain",
    "(d) Single Hop",
    "(e) Adversarial",
]

# =====================================================
# Leitura dos dados
# =====================================================

data = {}

for cat in CATEGORY_MAP.values():
    data[cat] = {
        "k": [],
        "f1": [],
        "bleu": []
    }

for k, path in experiments:

    with open(path, "r", encoding="utf-8") as f:
        result = json.load(f)

    metrics = result["aggregate_metrics"]

    for key, name in CATEGORY_MAP.items():

        data[name]["k"].append(k)

        data[name]["f1"].append(
            metrics[key]["f1"]["mean"] * 100
        )

        data[name]["bleu"].append(
            metrics[key]["bleu1"]["mean"] * 100
        )

# =====================================================
# Figura
# =====================================================

fig = plt.figure(figsize=(14, 7))

gs = GridSpec(
    2,
    6,
    figure=fig,
    wspace=0.9,
    hspace=0.65
)

axes = [
    fig.add_subplot(gs[0, 0:2]),
    fig.add_subplot(gs[0, 2:4]),
    fig.add_subplot(gs[0, 4:6]),
    fig.add_subplot(gs[1, 1:3]),
    fig.add_subplot(gs[1, 3:5]),
]

bar_width = 0.35

# =====================================================
# Plota cada categoria
# =====================================================

for ax, category, title in zip(
    axes,
    CATEGORY_MAP.values(),
    TITLES
):

    k_values = np.array(data[category]["k"])
    f1 = np.array(data[category]["f1"])
    bleu = np.array(data[category]["bleu"])

    # Ordena pelo valor de k
    order = np.argsort(k_values)

    k_values = k_values[order]
    f1 = f1[order]
    bleu = bleu[order]

    x = np.arange(len(k_values))

    bars1 = ax.bar(
        x - bar_width/2,
        f1,
        width=bar_width,
        label="F1"
    )

    bars2 = ax.bar(
        x + bar_width/2,
        bleu,
        width=bar_width,
        label="BLEU-1"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(k_values)

    ax.set_xlabel("k values")

    ax.grid(True, alpha=0.3)

    ax.legend(fontsize=9)

    # Ajuste automático do eixo Y

    ymin = min(np.min(f1), np.min(bleu))
    ymax = max(np.max(f1), np.max(bleu))

    margin = (ymax - ymin) * 0.15

    ax.set_ylim(
        ymin - margin,
        ymax + margin
    )

    # Valores sobre as barras

    for bar in bars1:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width()/2,
            height + margin*0.05,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    for bar in bars2:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width()/2,
            height + margin*0.05,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    # Título embaixo do gráfico

    ax.set_title(
        title,
        fontsize=18,
        fontfamily="serif",
        y=-0.35
    )

# =====================================================
# Salva
# =====================================================

plt.savefig(
    "k_sensitivity.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    "k_sensitivity.pdf",
    bbox_inches="tight"
)

plt.show()