import numpy as np

def classification_metrics(y_true: list[int], y_pred: list[int], average: str = "micro", pos_label: int = 1) -> dict:
    """
    Returns a dictionary containing accuracy, precision, recall, and f1. Rounding to six decimals is optional.
    """
    # Write code here
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = np.mean(y_true == y_pred)

    def save_div(a,b):
        return a/b if b != 0 else 0.0

    def compute_metric(tp, fp, fn):

        precision = save_div(tp, fp+ tp)
        recall = save_div(tp, tp + fn)

        f1 = save_div(2 * precision * recall , precision + recall)

        return precision, recall, f1

    if average == "binary":

        tp = np.sum((y_pred== pos_label) & (y_true == pos_label))
        fp = np.sum((y_pred == pos_label) & (y_true != pos_label))
        fn = np.sum((y_pred != pos_label) & (y_true == pos_label))

        precision, recall, f1 = compute_metric(tp,fp,fn) 
    else:
        labels = np.union1d(y_true, y_pred)
        scores,supports, tps, fps, fns = [], [], [], [], []
        
        for c in labels:

            tp = np.sum((y_pred == c) & (y_true == c))
            fp = np.sum((y_pred == c) & (y_true != c))

            fn = np.sum((y_pred != c) & (y_true == c))

            scores.append(compute_metric(tp,fp,fn))
            supports.append(tp+fn)  
            tps.append(tp)
            fps.append(fp)
            fns.append(fn)



        if average == "micro":
            precision, recall, f1 = compute_metric(
                sum(tps), sum(fps), sum(fns)
            )

        elif average == "macro":
            precision, recall, f1 = np.mean(scores, axis= 0)



        elif average == "weighted":
            precision, recall, f1 = np.average(
                scores, axis=0, weights=supports
            )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }