"""Plotly figures with one restrained, consistent style."""
import plotly.graph_objects as go

ACCENT = "#2563EB"
COLORS = {"PSG-M": ACCENT, "PSG-B": "#0D9488", "G-M": "#7C3AED", "PSG": "#F59E0B", "G": "#9CA3AF",
          "Weighted covering": "#DC2626", "Jaccard filter": "#6B7280", "Top-K lift": "#A78BFA",
          "Tree leaves": "#059669", "contact all": "#111827"}


def _style(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), template="simple_white",
                      font=dict(size=13), legend=dict(orientation="h", y=-0.25, x=0))
    fig.update_xaxes(showgrid=True, gridcolor="#EEF0F4", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#EEF0F4", zeroline=False)
    return fig


def cumulative(rules):
    x = list(range(1, len(rules) + 1))
    fig = go.Figure(go.Bar(x=x, y=rules["New churners found"], name="New churners found", marker_color="#BFD3F8"))
    fig.add_trace(go.Scatter(x=x, y=rules["Cumulative recall"], name="Cumulative recall", yaxis="y2",
                             mode="lines+markers", line=dict(color=ACCENT, width=3)))
    fig.update_layout(yaxis=dict(title="New churners found"),
                      yaxis2=dict(title="Cumulative recall", overlaying="y", side="right", range=[0, 1],
                                  tickformat=".0%", showgrid=False),
                      xaxis=dict(title="Rule (selection order)", dtick=1))
    fig = _style(fig, 300)
    fig.update_layout(legend=dict(orientation="h", y=1.18, x=0), margin=dict(l=10, r=10, t=50, b=10))
    return fig


def tradeoff(sweep, methods, live=None, live_label=""):
    fig = go.Figure()
    for m in methods:
        g = sweep[sweep.method == m].sort_values("L")
        if g.empty:
            continue
        fig.add_trace(go.Scatter(x=g.recall, y=g.precision, mode="lines+markers", name=m,
                                 line=dict(color=COLORS.get(m), width=3 if m == "PSG-M" else 1.6),
                                 marker=dict(size=7), customdata=g.L,
                                 hovertemplate="%{fullData.name}<br>L=%{customdata}<br>recall %{x:.0%}<br>precision %{y:.0%}<extra></extra>"))
    if live:
        fig.add_trace(go.Scatter(x=[live[0]], y=[live[1]], mode="markers", name=live_label,
                                 marker=dict(symbol="diamond", size=15, color="#111827", line=dict(color="white", width=2))))
    fig.update_xaxes(title="Churners found (recall)", tickformat=".0%")
    fig.update_yaxes(title="Precision of the flagged customers", tickformat=".0%")
    return _style(fig, 420)


def net_benefit(nb, methods):
    fig = go.Figure()
    for m in methods:
        if m in nb:
            fig.add_trace(go.Scatter(x=nb.index, y=nb[m], mode="lines+markers", name=m,
                                     line=dict(color=COLORS.get(m), width=3 if m == "PSG-M" else 1.6)))
    fig.add_hline(y=0, line_color="#111827", line_width=1)
    fig.update_xaxes(title="Value-to-cost ratio R (retained value x success rate / contact cost)")
    fig.update_yaxes(title="Net benefit per 1,000 customers (units of contact cost)")
    return _style(fig, 380)
