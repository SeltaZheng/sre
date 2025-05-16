import time
import random
import numpy as np
from tqdm import tqdm
import torch

def set_seeds(seed):
    """
    Set random seeds for reproducibility across all random number generators.

    Args:
        seed (int): The random seed to use
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_output_shape(model, input_shape=(1, 3, 224, 224)):
    """
    Determine the output shape of a model given an input shape.

    Args:
        model (torch.nn.Module): The model to analyze
        input_shape (tuple, optional): Input tensor shape. Defaults to (1, 3, 224, 224).

    Returns:
        tuple: The output shape of the model
    """
    x = torch.randn(*input_shape)
    out = model(x)
    return out.shape

class MetricLogger(object):
    """
    Utility class for logging and tracking metrics during training.

    This class provides methods to track running averages of metrics
    during training and validation.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        """
        Update the metrics with a new value.

        Args:
            val (float): The value to update with
            n (int, optional): The weight of the value. Defaults to 1.
        """
        self.val = val
        self.count += n
        self.sum += val * n
        self.avg = self.sum / self.count

def fit(model, criterion, optimizer, train_dl, device, epoch_num=None, verbose=False):
    """
    Train the model for one epoch.

    Args:
        model (torch.nn.Module): The model to train
        criterion (torch.nn.Module): The loss function
        optimizer (torch.optim.Optimizer): The optimizer
        train_dl (torch.utils.data.DataLoader): Training data loader
        device (torch.device): Device to train on
        epoch_num (int, optional): Current epoch number for logging. Defaults to None.
        verbose (bool, optional): Whether to print progress during training. Defaults to False.

    Returns:
        float: Average loss for the epoch
    """
    model.train()
    batch_loss_logger = MetricLogger()
    batch_time_logger = MetricLogger()

    for bidx, batch in tqdm(enumerate(train_dl), total=len(train_dl), desc="Training", leave=False):
        batch_starttime = time.time()

        inputs1, inputs2, labels = batch
        if next(model.parameters()).is_cuda:
            inputs1 = inputs1.to(device)
            inputs2 = inputs2.to(device)
            labels = labels.to(device)
        optimizer.zero_grad()
        outputs1, outputs2 = model(inputs1, inputs2)
        loss = criterion(outputs1, outputs2, labels)
        batch_loss_logger.update(loss.item())
        loss.backward()
        optimizer.step()

        batch_endtime = time.time()
        batch_time_logger.update(batch_endtime - batch_starttime)

        if verbose and (bidx % 10 == 9):
            print(f"  Batch {bidx}: loss = {batch_loss_logger.avg:.4f}")

    return batch_loss_logger.avg


def validate(model, criterions, dl, device):
    """
    Validate the model on a validation dataset.

    Args:
        model (torch.nn.Module): The model to validate
        criterions (list): List of loss functions to evaluate
        dl (torch.utils.data.DataLoader): Validation data loader
        device (torch.device): Device to validate on

    Returns:
        list: List of average loss values for each criterion
    """
    model.eval()
    criterion_loggers = [MetricLogger() for i in range(len(criterions))]
    with torch.no_grad():
        for bidx, batch in tqdm(enumerate(dl), total=len(dl), desc="Validating", leave=False):
            model_outputs = {}
            for i, c in enumerate(criterions):
                if "outputs1" not in model_outputs.keys():
                    inputs1, inputs2, labels = batch
                    if next(model.parameters()).is_cuda:
                        inputs1, inputs2, labels = (
                            inputs1.to(device),
                            inputs2.to(device),
                            labels.to(device),
                        )
                    outputs1, outputs2 = model(inputs1, inputs2)
                    model_outputs["outputs1"] = outputs1
                    model_outputs["outputs2"] = outputs2
                else:
                    outputs1, outputs2 = (
                        model_outputs["outputs1"],
                        model_outputs["outputs2"],
                    )
                cval = c(outputs1, outputs2, labels)
                criterion_loggers[i].update(cval.item())
    return [cl.avg for cl in criterion_loggers]
