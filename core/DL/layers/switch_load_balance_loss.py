import torch
import torch.nn as nn


class SwitchLoadBalanceLoss(nn.Module):
    """
    Load balance auxiliary loss from Switch Transformers.

    Given:
      probs: router probabilities of shape (B, E)
      hard_mask: one hot tensor of chosen experts of shape (B, E)
                 for top 1 routing this is one hot per row

    Computes:
      L_aux = E * sum_j mean_i p_{i,j} * mean_i m_{i,j}
      where p are router probs and m is the hard one hot assignment
    """

    def __init__(self, num_experts: int, k: int):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be positive")
        self.num_experts = num_experts
        self.k = k

    def forward(
        self,
        probs: torch.Tensor,  # (B, E) softmax outputs of the gate
        hard_mask: torch.Tensor,  # (B, E) one hot of chosen expert
    ) -> tuple[torch.Tensor, dict]:
        # Load balancing loss from the paper
        P = probs.mean(dim=0)  # mean router prob per expert, shape (E,)
        F_frac = (
            hard_mask.mean(dim=0) / self.k
        )  # fraction of samples picking each expert, shape (E,)
        aux_loss = self.num_experts * torch.sum(P * F_frac)

        return aux_loss, {
            "prob_mean_per_expert": P.detach(),
            "fraction_top1_per_expert": F_frac.detach(),
        }
