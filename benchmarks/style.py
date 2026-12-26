"""Shared order, colors and symbols for benchmark tables and figures."""

DESIGN_STYLE = {
    "srs": {"color": "#767676", "marker": "circle", "label": "Uniform"},
    "core_plus_tail": {
        "color": "#B36B00",
        "marker": "square",
        "label": "Core + uniform tail",
    },
    "pps": {"color": "#0072B2", "marker": "triangle-up", "label": "Clipped PPS"},
    "pps_oracle_norms": {
        "color": "#007E61",
        "marker": "diamond",
        "label": "Clipped PPS, $a_j^2$ known",
    },
}
DESIGN_ORDER = ["srs", "core_plus_tail", "pps", "pps_oracle_norms"]
