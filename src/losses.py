import torch
import torch.nn as nn

class RankNetLoss(nn.Module):
    """
    Implementation of the RankNet loss function for learning to rank
    using a binary cross entropy (BCE) loss.
    """

    def __init__(self):
        super(RankNetLoss, self).__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, inputs_i, inputs_j, targets):
        """
        Forward pass for the RankNet loss function.

        Args:
            inputs_i (torch.Tensor): Scores for the first items in pairs
            inputs_j (torch.Tensor): Scores for the second items in pairs
            targets (torch.Tensor): Ground truth labels (-1 if j>i, 1 if i>j, 0 if i=j)

        Returns:
            torch.Tensor: The computed loss value
        """
        oij = inputs_i - inputs_j
        Pij = torch.sigmoid(oij)
        target_probs = 0.5 * (targets + 1)
        loss = self.bceloss(Pij, target_probs)
        return loss
