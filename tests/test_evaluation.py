from fraud_detection.evaluation import choose_threshold, evaluate_predictions

def test_metrics_are_bounded():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    threshold = choose_threshold(y, p)
    result = evaluate_predictions(y, p, threshold)
    assert 0 <= result["average_precision"] <= 1
    assert 0 <= result["f1"] <= 1
    assert len(result["confusion_matrix"]) == 2
