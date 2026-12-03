
import matplotlib.pyplot as plt
# import os

# 2024 test results, gotten from report's tables
# table name: 2024 Traditional Machine Learning Test Results
# C. Deep Learning Model Results

f1_score_lr = 0.0220
f1_score_rf = 0.4733
f1_score_xgb = 0.4172
f1_score_cnn = 0.5732
f1_score_resnet = 0.5198

ap_lr = 0.0120
ap_rf = 0.4458
ap_xgb = 0.2704
ap_cnn = 0.4502
ap_resnet = 0.5268

models = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "Custom CNN*",
    "ResNet-50*"
]

f1_scores = [
    f1_score_lr,
    f1_score_rf,
    f1_score_xgb,
    f1_score_cnn,
    f1_score_resnet
]

ap_scores = [
    ap_lr,
    ap_rf,
    ap_xgb,
    ap_cnn,
    ap_resnet
]

# Create grouped bar chart
x = range(len(models))
width = 0.36

fig, ax = plt.subplots(figsize=(12, 6))

f1_bars = ax.bar(
    [i - width / 2 for i in x],
    f1_scores,
    width,
    label="F1-score",
    color="#1F4E79"
)

ap_bars = ax.bar(
    [i + width / 2 for i in x],
    ap_scores,
    width,
    label="Average Precision (AP)",
    color="#E05A47"
)

# Display metric values above bars
ax.bar_label(f1_bars, fmt="%.4f", padding=4)
ax.bar_label(ap_bars, fmt="%.4f", padding=4)

# Graph formatting
ax.set_title(
    "Overall Model Comparison — 2024 Test Results",
    fontsize=17,
    fontweight="bold"
)

ax.set_ylabel("Score")
ax.set_xticks(list(x))
ax.set_xticklabels(models)
ax.set_ylim(0, 0.7)
ax.legend(loc="upper left")
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=0.2)

# Evaluation methodology note
fig.text(
    0.5, 0.025,
    "* CNN and ResNet-50 metrics are prevalence-adjusted "
    "(20x negative-sample weighting).\n"
    "Traditional models were evaluated on the full test dataset.",
    ha="center",
    fontsize=10
)

fig.tight_layout(rect=[0, 0.10, 1, 1])


# plt.savefig(
#     "overall_model_comparison_2024.png",
#     dpi=300,
#     bbox_inches="tight"
# )

# may use for powerpoint
# plt.savefig(
#     "overall_model_comparison_2024.svg",
#     bbox_inches="tight"
# )
# assuming outputs exist else use os.makedirs with exist_ok

plt.savefig(
    "outputs/overall_model_comparison_2024.png",
    dpi=300,
    bbox_inches="tight"
)

# powerpoint
plt.savefig(
    "outputs/overall_model_comparison_2024.svg",
    bbox_inches="tight"
)

plt.show()


