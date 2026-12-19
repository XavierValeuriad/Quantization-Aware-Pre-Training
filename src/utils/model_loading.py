"""
Strict loading of pretrained models.

To test: `python -m doctest -v src/utils/model_loading.py`
"""
import logging
from pathlib import Path
from typing import Any, Sequence, Type, Union

from transformers import PreTrainedModel


def from_pretrained_strict(
    model_class: Type[PreTrainedModel],
    model_path: Union[str, Path],
    may_be_missing: Sequence[str] = (),
    **kwargs: Any,
) -> PreTrainedModel:
    """
    Same as `model_class.from_pretrained`, but an incomplete load raises.

    By default, transformers draws the weights missing from the checkpoint at
    random and only logs a warning, which `src.config.core` hides (verbosity set
    to "error"). Only keys starting with a prefix in `may_be_missing` (the new
    task head in fine-tuning) are allowed to be missing.

    >>> import tempfile
    >>> from transformers import CamembertConfig, CamembertModel, CamembertForMaskedLM, CamembertForTokenClassification
    >>> cfg = CamembertConfig(vocab_size=10, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
    ...                       intermediate_size=8, max_position_embeddings=12)
    >>> no_head, full = tempfile.mkdtemp(), tempfile.mkdtemp()
    >>> CamembertModel(cfg).save_pretrained(no_head)         # what AutoModel stores: no MLM head
    >>> CamembertForMaskedLM(cfg).save_pretrained(full)
    >>> from_pretrained_strict(CamembertForMaskedLM, no_head)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: ... 6 weight(s) missing from the checkpoint ...
    >>> type(from_pretrained_strict(CamembertForMaskedLM, full)).__name__
    'CamembertForMaskedLM'
    >>> m = from_pretrained_strict(CamembertForTokenClassification, no_head, may_be_missing=["classifier."])
    >>> from_pretrained_strict(CamembertForTokenClassification, no_head)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: ... 2 weight(s) missing from the checkpoint ...
    """
    model, info = model_class.from_pretrained(str(model_path), output_loading_info=True, **kwargs)

    allowed = tuple(may_be_missing)
    missing = sorted(k for k in info["missing_keys"] if not k.startswith(allowed))
    if missing:
        raise ValueError(
            f"Incomplete load of {model_path} as {model_class.__name__}: {len(missing)} weight(s) missing "
            f"from the checkpoint would be random: {missing[:8]}"
        )
    if info["mismatched_keys"]:
        raise ValueError(f"Incomplete load of {model_path}: shape mismatch for {info['mismatched_keys'][:8]}")

    new_head = sorted(info["missing_keys"])
    unused = sorted(k for k in info["unexpected_keys"] if "quantizer." not in k)
    logging.info(f"Strict load of {model_path}: new head {new_head or 'none'}, unused keys {unused or 'none'}.")
    return model
