"""Change-class metrics from ONE confusion matrix summed over the whole test set
(not an average of per-image scores). Threshold 0.5 on the sigmoid output."""


class Confusion:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, pred, gt):
        """pred, gt: bool tensors of the same shape."""
        self.tp += int((pred & gt).sum())
        self.fp += int((pred & ~gt).sum())
        self.fn += int((~pred & gt).sum())
        self.tn += int((~pred & ~gt).sum())

    def compute(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        div = lambda a, b: a / b if b else 0.0
        return {
            "precision": div(tp, tp + fp),
            "recall": div(tp, tp + fn),
            "f1": div(2 * tp, 2 * tp + fp + fn),
            "iou": div(tp, tp + fp + fn),
            "oa": div(tp + tn, tp + fp + fn + tn),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
