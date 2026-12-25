
"""
Safety classification for battery thermal-management predictions.
"""


def classify_safety(
    max_temp_c: float,
    delta_t_c: float
) -> str:
    """
    Classify predicted battery thermal conditions.

    CRITICAL takes priority over WARNING.
    Temperatures below 15 C are provisionally classified WARNING.
    """

    # Critical conditions
    if max_temp_c > 50 or delta_t_c > 7:
        return "CRITICAL"

    # Warning conditions
    if (
        max_temp_c < 15
        or max_temp_c >= 45
        or delta_t_c >= 5
    ):
        return "WARNING"

    return "SAFE"


def get_recommendation(status: str) -> str:
    """Return a plain-English recommendation for each status."""

    recommendations = {
        "SAFE": (
            "Thermal conditions are within the defined operating "
            "limits. Continue monitoring the battery."
        ),
        "WARNING": (
            "Thermal conditions are approaching or outside the "
            "expected operating range. Review coolant flow and "
            "inlet temperature."
        ),
        "CRITICAL": (
            "Critical thermal conditions detected. Immediate review "
            "by a qualified thermal engineer is required."
        )
    }

    return recommendations[status]
