# -------------------ConformalMPR: losses.py------------------- #
# Author: Miriam Simm                                           #
# Email: miriam.simm@kit.edu                                    #
# Description: Loss functions for quantile regression training. #
# ------------------------------------------------------------- #

import torch


def quantile_loss(y_pred, y_true, quantiles):  # https://github.com/yromano/cqr/blob/master/cqr/torch_models.py#L275, line 307ff
    assert not y_true.requires_grad
    assert y_pred.size(0) == y_true.size(0)
    losses = []

    for i, quantile in enumerate(quantiles):
        error = y_true - y_pred[:, i]
        lower = quantile * error
        upper = (quantile - 1) * error
        losses.append(torch.max(upper, lower).unsqueeze(1))
    return torch.mean(torch.sum(torch.cat(losses, dim=1), dim=1))
