

def convert_anomaly_labels(predictions):
    return [1 if x == -1 else 0 for x in predictions]