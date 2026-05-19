PLOT_NAME = "MyDiagnosticPlot"
PLOT_TYPE = "plotly"


def render(data_bundle, config=None):
    import plotly.express as px

    table = data_bundle.get("parameter_search_value")
    if table is None or table.empty:
        return px.scatter(title="No data")
    return px.bar(table, x="parameter", y="search_value_score", title=PLOT_NAME)
