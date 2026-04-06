def severity_to_score(label):
    mapping = {
        "normal": 0,
        "mild": 1,
        "moderate": 2
    }
    return mapping[label]


def grade(pred_label, true_label, confidence):
    """
    Returns score between 0.0 and 1.0
    """

    pred_score = severity_to_score(pred_label)
    true_score = severity_to_score(true_label)

    # 1. classification accuracy (distance-based)
    distance = abs(pred_score - true_score)
    accuracy_score = max(0, 1 - (distance / 2))  # normalized

    # 2. confidence calibration
    confidence_score = max(0, 1 - abs(confidence - 0.8))

    # final score
    final_score = (0.7 * accuracy_score) + (0.3 * confidence_score)

    return round(final_score, 3)