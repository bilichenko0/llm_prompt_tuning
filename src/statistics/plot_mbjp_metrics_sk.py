import json
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] 
METRICS_PATH = ROOT / "statistics" / "metrics.json"
OUT_DIR = ROOT / "statistics" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS_SK = {
    "list_string": "Zoznamy a reťazce",
    "number_math": "Čísla a matematika",
    "other": "Ostatné",
    "array_grid": "Polia a mriežky",
    "sorting": "Triedenie",
    "binary": "Binárne operácie",
}

with open(METRICS_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

sol_ccn = [d["metrics"]["solution_ccn"] for d in data]
sol_nloc = [d["metrics"]["solution_nloc"] for d in data]
test_count = [d["metrics"]["test_count"] for d in data]
domains = Counter(d["metrics"]["domain"] for d in data)
dom_keys = [k for k, _ in domains.most_common()]
dom_labels = [DOMAINS_SK.get(k, k) for k in dom_keys]
dom_vals = [domains[k] for k in dom_keys]

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

# Obr. 4.1: metric_distributions.png
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

p1 = axes[0].violinplot([sol_ccn], showmeans=True, showmedians=True)
p1["bodies"][0].set_facecolor("#4C72B0")
p1["bodies"][0].set_alpha(0.65)
axes[0].set_title("Cyklomatická zložitosť riešenia (CCN)")
axes[0].set_xlabel("Metrika dátovej sady")
axes[0].set_ylabel("Hodnota CCN")
axes[0].set_xticks([1])
axes[0].set_xticklabels(["Vzorové riešenia (n=874)"])
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

p2 = axes[1].violinplot([sol_nloc], showmeans=True, showmedians=True)
p2["bodies"][0].set_facecolor("#55A868")
p2["bodies"][0].set_alpha(0.65)
axes[1].set_title("Počet riadkov kódu riešenia (NLOC)")
axes[1].set_xlabel("Metrika dátovej sady")
axes[1].set_ylabel("Počet riadkov kódu")
axes[1].set_xticks([1])
axes[1].set_xticklabels(["Vzorové riešenia (n=874)"])
axes[1].grid(axis="y", linestyle="--", alpha=0.5)

axes[2].bar(range(len(dom_keys)), dom_vals, color="#DD8452", edgecolor="black", alpha=0.85)
axes[2].set_title("Početnosť aplikačných domén")
axes[2].set_xlabel("Aplikačná doména úlohy")
axes[2].set_ylabel("Počet úloh")
axes[2].set_xticks(range(len(dom_keys)))
axes[2].set_xticklabels(dom_labels, rotation=25, ha="right")
axes[2].grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(OUT_DIR / "metric_distributions.png")
plt.close(fig)

# Obr. 4.2: metric_histograms.png
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

axes[0].hist(sol_ccn, bins=range(1, max(sol_ccn) + 2), color="#4C72B0", edgecolor="black", alpha=0.85, align="left")
axes[0].set_title("Histogram cyklomatickej zložitosti (CCN)")
axes[0].set_xlabel("Cyklomatická zložitosť (CCN)")
axes[0].set_ylabel("Počet úloh")
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

axes[1].hist(sol_nloc, bins=15, color="#55A868", edgecolor="black", alpha=0.85)
axes[1].set_title("Histogram počtu riadkov kódu (NLOC)")
axes[1].set_xlabel("Počet riadkov kódu (NLOC)")
axes[1].set_ylabel("Počet úloh")
axes[1].grid(axis="y", linestyle="--", alpha=0.5)

axes[2].bar(range(len(dom_keys)), dom_vals, color="#8172B2", edgecolor="black", alpha=0.85)
axes[2].set_title("Rozdelenie úloh podľa domén")
axes[2].set_xlabel("Aplikačná doména úlohy")
axes[2].set_ylabel("Počet úloh")
axes[2].set_xticks(range(len(dom_keys)))
axes[2].set_xticklabels(dom_labels, rotation=25, ha="right")
axes[2].grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(OUT_DIR / "metric_histograms.png")
plt.close(fig)