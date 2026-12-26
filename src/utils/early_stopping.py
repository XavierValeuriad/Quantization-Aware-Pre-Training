"""
Early stopping that waits until the model has started to learn.

To test: `python -m doctest -v src/utils/early_stopping.py`
"""
from transformers import EarlyStoppingCallback

# F1 above which a run counts as learning. A constant, not a config entry: the config is hashed
# in the run ids, and the runs that exceed this score before their patience runs out stop at the
# same step as with the standard callback, so their results stay valid under the same id.
LEARNING_STARTED_ABOVE = 0.2


class EarlyStoppingOnceLearning(EarlyStoppingCallback):
    """
    Same as `EarlyStoppingCallback`, but the patience only counts once the best score has
    exceeded `LEARNING_STARTED_ABOVE`.

    The F1 of a strongly quantized model can stay near 0 for many evaluations before it takes
    off. The standard callback counts them as evaluations without progress and ends the run
    before it has learned anything. A run that never learns goes to its maximum duration.

    >>> from types import SimpleNamespace as NS
    >>> def stops_at(callback, scores):  # evaluation that ends the run, None if it goes to the end
    ...     args = NS(greater_is_better=True, metric_for_best_model="overall_f1")
    ...     state, control = NS(best_metric=None), NS(should_training_stop=False)
    ...     for i, score in enumerate(scores, 1):
    ...         callback.on_evaluate(args, state, control, {"eval_overall_f1": score})
    ...         if control.should_training_stop:
    ...             return i
    ...         state.best_metric = max(score, state.best_metric or 0.0)  # the Trainer does it after the callbacks
    >>> late = [0.0] * 5 + [0.003] + [0.0] * 5 + [0.3, 0.6, 0.5, 0.5, 0.5]  # takes off at the 12th evaluation
    >>> stops_at(EarlyStoppingCallback(3), late), stops_at(EarlyStoppingOnceLearning(3), late)
    (4, 16)
    >>> usual = [0.5, 0.7, 0.6, 0.6, 0.6, 0.8]
    >>> stops_at(EarlyStoppingCallback(3), usual), stops_at(EarlyStoppingOnceLearning(3), usual)
    (5, 5)
    >>> print(stops_at(EarlyStoppingOnceLearning(3), [0.0] * 100))
    None
    """

    def check_metric_value(self, args, state, control, metric_value):
        super().check_metric_value(args, state, control, metric_value)
        best = metric_value if state.best_metric is None else max(metric_value, state.best_metric)
        if args.greater_is_better and best <= LEARNING_STARTED_ABOVE:
            self.early_stopping_patience_counter = 0
