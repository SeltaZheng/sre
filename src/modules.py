import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from utils import get_output_shape

class ResNet18(nn.Module):
    """
    Wrapper class for the ResNet18 model with optional truncation.

    This class loads a pretrained ResNet18 model and allows truncating
    a specified number of layers from the end, which is useful for
    feature extraction.
    """

    def __init__(self, pretrained=True, truncate=0):
        """
        Initialize the ResNet18 model.

        Args:
            pretrained (bool, optional): Whether to use pretrained weights. Defaults to True.
            truncate (int, optional): Number of layers to remove from the end. Defaults to 0.
        """
        super(ResNet18, self).__init__()
        self.model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        if truncate > 0:
            self.model = nn.Sequential(*list(self.model.children())[:-truncate])

    def forward(self, x):
        """
        Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor

        Returns:
            torch.Tensor: Output features
        """
        x = self.model(x)
        return x


class RankNetModule(nn.Module):
    """
    Neural network module for ranking streamflow images.

    This module combines a ResNet18 backbone with custom fully-connected
    layers to produce a score that can be used for ranking images based on
    streamflow level.
    """

    def __init__(
        self,
        input_shape=(3, 384, 512),
        transforms=[],
        truncate=2,
        num_hlayers=[256, 64],
    ):
        """
        Initialize the RankNet module.

        Args:
            input_shape (tuple, optional): Expected input image dimensions (channels, height, width).
                                           Defaults to (3, 384, 512).
            transforms (list, optional): Image transformation pipelines. Defaults to [].
            truncate (int, optional): Number of layers to remove from the ResNet backbone.
                                      Defaults to 2.
            num_hlayers (list, optional): List specifying sizes of hidden layers.
                                          Defaults to [256, 64].
        """
        super().__init__()
        self.input_shape = input_shape
        self.input_nchannels = input_shape[0]
        self.input_height = input_shape[1]
        self.input_width = input_shape[2]
        self.transforms = transforms

        # Backbone selection
        self.resnetbody = ResNet18(pretrained=True, truncate=truncate)

        # Get output filters
        num_filters = get_output_shape(self.resnetbody, input_shape=(1, *input_shape))[1]
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

        # Fully connected layers
        fclayer_modules = [nn.Linear(num_filters, num_hlayers[0]), nn.ReLU()]
        for i in range(1, len(num_hlayers)):
            fclayer_modules.extend([
                nn.Linear(num_hlayers[i - 1], num_hlayers[i]), nn.ReLU()
            ])
        fclayer_modules.extend([nn.Linear(num_hlayers[-1], 1)])
        self.fclayers = nn.Sequential(*fclayer_modules)

    def forward_single(self, x):
        """
        Forward pass for a single image.

        Args:
            x (torch.Tensor): Input image tensor

        Returns:
            torch.Tensor: Predicted streamflow score
        """
        x = self.resnetbody(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fclayers(x)
        x = x.squeeze()
        return x

    def forward(self, input1, input2=None):
        """
        Forward pass supporting both single image and image pair modes.

        Args:
            input1 (torch.Tensor): First input image tensor
            input2 (torch.Tensor, optional): Second input image tensor. Defaults to None.

        Returns:
            torch.Tensor or tuple: If input2 is None, returns score for input1.
                                   Otherwise, returns scores for both inputs.
        """
        if input2 is None:
            return self.forward_single(input1)
        else:
            output1 = self.forward_single(input1)
            output2 = self.forward_single(input2)
            return output1, output2
