"""Aggregate-only explanation figures shared with the analysis notebook."""
from matplotlib.figure import Figure


def figures(report):
    joint = Figure(figsize=(10, 5.5), layout="constrained")
    curves = Figure(figsize=(10, 3.6), layout="constrained")
    axes = joint.subplots(1, 2, sharey=True)
    probes = curves.subplots(1, 2, sharey=True)
    labels = list(report["feature_groups"])
    colors = ["#25628c", "#008375"]
    joint.suptitle("Grouped permutation importance · development validation", weight="bold")
    for ax, (name, model), color in zip(axes, report["models"].items(), colors):
        importance = model["groups"]["importance"]
        means = [importance[c]["delta_mae"] for c in labels]
        sd = [importance[c]["fold_sd"] for c in labels]
        ax.axvline(0, color="#748395", lw=1)
        ax.barh(labels, means, xerr=sd, color=color, height=.58,
                error_kw={"ecolor": "#303c49", "capsize": 2, "elinewidth": 1})
        ax.set(title=name.replace("_", " ").title(), xlabel="Change in macro MAE ± one fold SD")
        for panel, (feature, values) in zip(probes, model["partial_dependence"].items()):
            panel.plot(report["percentiles"], values, marker="o", color=color,
                       label=name.replace("_", " ").title())
            panel.set(title=feature, xlabel="Training percentile", xticks=report["percentiles"])
    for ax in [*axes, *probes]:
        ax.spines[["top", "right"]].set_visible(False)
    curves.suptitle("Partial dependence · development validation", weight="bold")
    probes[0].set_ylabel("Mean predicted Q1")
    probes[1].legend(frameon=False)
    return {"group_importance": joint, "partial_dependence": curves}
