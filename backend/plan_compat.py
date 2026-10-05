from backend.models import AnalysisPlan


def upgrade_legacy_survival_rate(plan: AnalysisPlan) -> AnalysisPlan:
    """Repair pending plans produced before conditional rates were supported.

    This targets the concrete Titanic death-rate request: Survived=0 deaths
    divided by everyone in each Sex group. The first chart shows the rate;
    additional matching charts show the numerator count for context.
    """
    goal = plan.goal.replace(" ", "")
    if "死亡率" not in goal or "Survived=0" not in goal or "總人數" not in goal:
        return plan
    updated = plan.model_copy(deep=True)
    repaired = 0
    for chart in updated.charts:
        if chart.x != "Sex" or chart.transform == "rate" or chart.aggregation != "count":
            continue
        death_filter = next((item for item in chart.filters
                             if item.column == "Survived" and item.op == "eq" and item.value in ("0", "0.0")), None)
        if death_filter is None:
            continue
        if repaired == 0:
            chart.title = "各性別死亡率"
            chart.chart_type = "bar"
            chart.y = None
            chart.transform = "rate"
            chart.rate_filter = death_filter
            chart.filters = [item for item in chart.filters if item is not death_filter]
            chart.rationale = "各性別死亡人數 ÷ 各性別總人數 × 100%"
        else:
            chart.title = "各性別死亡人數"
            chart.chart_type = "bar"
            chart.y = None
            chart.transform = "none"
            chart.rate_filter = None
        repaired += 1
    return updated if repaired else plan
