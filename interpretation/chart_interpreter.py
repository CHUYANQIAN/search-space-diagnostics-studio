from __future__ import annotations

from typing import Any

from interpretation.interpretation_templates import bilingual


CORE_CHARTS = [
    "parameter_importance_bar",
    "search_value_ranking",
    "correlation_heatmap",
    "interaction_heatmap",
    "target_distribution",
    "single_parameter_vs_fitness",
    "two_parameter_vs_fitness",
    "budget_allocation",
    "model_level_search_value",
    "hyperparameter_level_search_value",
]


def interpret_charts(context: dict[str, Any], language: str = "bilingual") -> dict[str, dict[str, str]]:
    return {name: _chart_text(name, language) for name in CORE_CHARTS}


def _chart_text(name: str, language: str) -> dict[str, str]:
    templates = {
        "parameter_importance_bar": (
            "该图显示不同参数对 fitness 变化的相对解释力，柱越高越值得优先检查。",
            "This chart shows relative explanatory power for fitness variation. Taller bars deserve earlier inspection.",
            "重点比较前几名与后续参数的差距，同时结合 confidence_label 判断是否可靠。",
            "Compare the gap between top-ranked and lower-ranked parameters, and read confidence labels before acting.",
        ),
        "search_value_ranking": (
            "该图排序哪些参数更值得继续搜索。",
            "This chart ranks which parameters are more worth continued search.",
            "Search value 综合重要性、敏感性、交互、稳定性与置信度；它不是最佳参数预测。",
            "Search value combines importance, sensitivity, interaction, stability, and confidence; it is not a best-parameter prediction.",
        ),
        "correlation_heatmap": (
            "该热力图帮助识别变量与 fitness 以及变量之间的相关关系。",
            "This heatmap helps identify correlations between variables and fitness, and among variables.",
            "高变量间相关可能带来多重共线性风险，使单个参数解释变得不稳定。",
            "High inter-variable correlation can introduce multicollinearity and make individual parameter explanations unstable.",
        ),
        "interaction_heatmap": (
            "该热力图突出可能需要联合搜索的参数组合。",
            "This heatmap highlights parameter pairs that may need joint search.",
            "交互强不代表因果关系；样本少时应先补充 trials 验证。",
            "Strong interaction is not a causal claim; with few samples, collect more trials first.",
        ),
        "target_distribution": (
            "该图展示 fitness 的分布是否集中、分散或存在极端值。",
            "This chart shows whether fitness is concentrated, spread out, or contains extremes.",
            "如果分布过窄，搜索空间可能低敏感；若极端值很多，需检查噪声和异常实验。",
            "A narrow distribution may indicate low sensitivity; many extremes suggest checking noise and anomalous trials.",
        ),
        "single_parameter_vs_fitness": (
            "该散点图展示单个参数与 fitness 的趋势。",
            "This scatter plot shows the relationship between one parameter and fitness.",
            "观察线性、非线性、阈值和异常点，再决定是否局部细搜。",
            "Look for linearity, nonlinearity, thresholds, and outliers before local fine search.",
        ),
        "two_parameter_vs_fitness": (
            "该图帮助寻找两个参数组合下的高 fitness 区域。",
            "This chart helps locate high-fitness regions across two parameters.",
            "若高性能区域只在特定组合出现，下一轮应考虑联合搜索。",
            "If high performance appears only in specific combinations, consider joint search next.",
        ),
        "budget_allocation": (
            "该图展示下一轮搜索预算的建议分配。",
            "This chart shows suggested next-round search budget allocation.",
            "预算多代表更值得继续探索，不代表该参数当前取值最优。",
            "More budget means more worth exploring, not that the current value is optimal.",
        ),
        "model_level_search_value": (
            "该图比较模型家族层面的继续搜索价值。",
            "This chart compares model-family-level value for continued search.",
            "关注均值、最好结果、稳定性和 trial_count，避免只看单次最佳表现。",
            "Consider mean, best result, stability, and trial count instead of only the best single run.",
        ),
        "hyperparameter_level_search_value": (
            "该图在每个模型内部比较超参数搜索价值。",
            "This chart compares hyperparameter search value within each model.",
            "不同模型的超参数不会强行混在一起解释；无变化参数不能计算可靠重要性。",
            "Hyperparameters are not mixed across models; no-variation parameters cannot yield reliable importance.",
        ),
    }
    zh_pre, en_pre, zh_det, en_det = templates.get(name, ("图表解释暂未配置。", "No chart interpretation is configured.", "", ""))
    return {"preliminary": bilingual(zh_pre, en_pre, language), "detailed": bilingual(zh_det, en_det, language)}
