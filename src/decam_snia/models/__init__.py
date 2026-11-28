"""Model zoo: SuperNNova (Baseline / MC-Dropout / BBB), Masked LC Transformer, XGBoost hybrid."""

from decam_snia.models.supernnova_bbb import BayesLinear, SuperNNovaBBBRNN  # noqa: F401
from decam_snia.models.supernnova_rnn import (  # noqa: F401
    LockedDropout,
    SuperNNovaBaselineRNN,
    SuperNNovaMCDropoutRNN,
)
from decam_snia.models.transformer import ContinuousTimeFourier, MaskedLightCurveTransformer  # noqa: F401
from decam_snia.models.xgboost_hybrid import XGBoostClassifierWrapper  # noqa: F401


def build_rnn(variant: str, input_dim: int, cfg) -> "object":
    """Factory from :class:`decam_snia.config.RNNConfig`."""
    if variant == "baseline":
        return SuperNNovaBaselineRNN(input_dim, cfg.hidden_dim, cfg.num_layers, cfg.num_classes, cfg.dropout, cfg.rnn_type)
    if variant == "mcdropout":
        return SuperNNovaMCDropoutRNN(input_dim, cfg.hidden_dim, cfg.num_layers, cfg.num_classes, cfg.locked_dropout,
                                      cfg.rnn_type)
    if variant == "bbb":
        return SuperNNovaBBBRNN(input_dim, cfg.hidden_dim, cfg.num_layers, cfg.num_classes, cfg.pi, cfg.log_sigma1,
                                cfg.log_sigma2, cfg.rho_init)
    raise ValueError(variant)
