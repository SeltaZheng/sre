import os
import shutil
import time
import json
import pandas as pd
import numpy as np
import torch
import torch.nn
import torch.utils.data
from torchvision.transforms import (
    Resize,
    RandomCrop,
    CenterCrop,
    RandomHorizontalFlip,
    RandomRotation,
    ColorJitter,
    Normalize,
    Compose,
    Grayscale,
)
from utils import (
    set_seeds,
    fit,
    validate,
)
from datasets import AnnotationsDataset
from modules import RankNetModule
from losses import RankNetLoss

def create_image_transforms(
    resize_shape,
    input_shape,
    decolorize=False,
    augmentation=True,
    normalization=True,
    means=None,
    stds=None,
):
    """
    Create image transformation pipelines for training and evaluation.

    Args:
        resize_shape (list): Target size for resizing images [height, width].
        input_shape (list): Target size for cropping images [height, width].
        decolorize (bool, optional): Whether to convert images to grayscale. Defaults to False.
        augmentation (bool, optional): Whether to apply data augmentation. Defaults to True.
        normalization (bool, optional): Whether to normalize images. Defaults to True.
        means (list, optional): Channel-wise mean values for normalization. Defaults to None.
        stds (list, optional): Channel-wise standard deviation values for normalization. Defaults to None.

    Returns:
        dict: Dictionary containing train and eval transformation pipelines.
    """
    image_transforms = {
        "train": [
            Resize(resize_shape),
        ],
        "eval": [
            Resize(resize_shape),
        ],
    }

    # decolorize
    if decolorize:
        image_transforms["train"].append(Grayscale(num_output_channels=3))
        image_transforms["eval"].append(Grayscale(num_output_channels=3))

    # augmentation
    image_transforms["train"].extend(
        [
            RandomCrop(input_shape),
            RandomHorizontalFlip(),
            RandomRotation(10),
            ColorJitter(),
        ]
    ) if augmentation else image_transforms["train"].append(
        CenterCrop(input_shape)
    )
    image_transforms["eval"].append(CenterCrop(input_shape))

    # normalization (except when decolorizing)
    if normalization and not decolorize:
        image_transforms["train"].append(Normalize(means, stds))
        image_transforms["eval"].append(Normalize(means, stds))

    # composition
    image_transforms["train"] = Compose(image_transforms["train"])
    image_transforms["eval"] = Compose(image_transforms["eval"])
    return image_transforms

def train(args):
    """
    Main training function for the Streamflow Rank Estimation model.

    This function handles the entire training pipeline including:
    - Loading and splitting the dataset
    - Computing image statistics
    - Creating image transforms
    - Building data loaders
    - Initializing the model, loss function, and optimizer
    - Training and validation loops
    - Model checkpointing

    Args:
        args: ArgumentParser object containing training parameters
    """
    print("=== SRE Model Training ===")
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"Images directory: {args.images_dir}")
    print(f"Annotations file: {args.annotations_file}")
    print(f"Output directory: {args.output_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_file = "model.pth"

    os.makedirs(args.output_dir, exist_ok=True)

    # Save configuration
    with open(os.path.join(args.output_dir, "train-args.json"), "w") as f:
        json.dump(vars(args), f, indent = 2)
    print(f"Configuration saved to {os.path.join(args.output_dir, 'train-args.json')}")

    if args.random_seed is not None:
        print(f"Setting random seed: {args.random_seed}")
        set_seeds(args.random_seed)

    # Data loading
    print("Loading annotations from file...")
    pairs_df = pd.read_csv(args.annotations_file)
    train_size = int(args.train_fraction * len(pairs_df))
    train_df = pairs_df.sample(n=train_size, replace=False)
    val_df = pairs_df.drop(train_df.index)
    print(f"Dataset split: {len(train_df)} training samples, {len(val_df)} validation samples")

    # Create datasets
    train_ds = AnnotationsDataset(
        train_df,
        args.images_dir,
    )

    # Calculate image statistics
    print("Computing image statistics...")
    img_sample_mean, img_sample_std = train_ds.compute_mean_std(args.num_image_stats, filename='filename_1')
    print(f"Image mean: {img_sample_mean}")
    print(f"Image std: {img_sample_std}")

    # Calculate image dimensions
    row = train_ds.get_row(0)
    image = train_ds.get_image(row["filename_1"])
    aspect = image.shape[2] / image.shape[1]
    resize_shape = [args.input_size, np.int32(args.input_size * aspect)]
    input_shape = [np.int32(args.input_size * 0.8), np.int32(args.input_size * 0.8 * aspect)]
    print(f"Input dimensions: {input_shape} (maintaining aspect ratio {aspect:.2f})")

    # Create image transformations
    image_transforms = create_image_transforms(
        resize_shape,
        input_shape,
        means=img_sample_mean,
        stds=img_sample_std,
        decolorize=False,
        augmentation=True,
        normalization=True,
    )
    train_ds.transform = image_transforms["train"]

    # Create validation dataset
    val_ds = AnnotationsDataset(
        val_df,
        args.images_dir,
        transform=image_transforms["eval"],
    )

    # Create data loaders
    print("Creating data loaders...")
    train_dl = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_dl = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # Initialize model
    print("Initializing model...")
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        print(f"Using GPU {args.gpu} for training")
    else:
        device = torch.device("cpu")
        print("Using CPU for training")

    model = RankNetModule(
        input_shape=(3, input_shape[0], input_shape[1]),
        transforms=image_transforms,
        truncate=2
    )

    # Freeze ResNet backbone initially
    print("Freezing backbone parameters (will unfreeze after epoch {})".format(args.unfreeze_after))
    for p in list(model.children())[0].parameters():
        p.requires_grad = False

    model = torch.nn.DataParallel(
       model,
       device_ids=[args.gpu,],
    )
    model.to(device)

    # Setup loss function and optimizer
    criterion = RankNetLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", patience=1, factor=0.5
    )

    # Setup metrics tracking
    metriclogs = {
        "epoch": [],
        "train_loss": [],
        "val_loss": []
    }

    # Start training
    print("\n=== Starting Training ===")
    print(f"Training for {args.epochs} epochs with batch size {args.batch_size}")
    min_val_loss = None

    for epoch in range(0, args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        metriclogs["epoch"].append(epoch)

        # Train
        start_time = time.time()
        train_loss = fit(
            model, criterion, optimizer, train_dl, device, epoch_num=epoch
        )
        train_time = time.time() - start_time
        metriclogs["train_loss"].append(train_loss)

        # Validate
        start_time = time.time()
        val_loss = validate(model, [criterion], val_dl, device)
        val_time = time.time() - start_time
        metriclogs["val_loss"].append(val_loss[0])

        # Print epoch summary
        print(f"Epoch {epoch+1} summary:")
        print(f"  Train loss: {train_loss:.4f} (took {train_time:.2f}s)")
        print(f"  Val loss: {val_loss[0]:.4f} (took {val_time:.2f}s)")

        # Update learning rate
        scheduler.step(val_loss[0])

        # Save checkpoint
        checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        epoch_checkpoint_file = f"epoch_{epoch:02d}.pth"
        epoch_checkpoint_save_path = os.path.join(
            checkpoint_dir, epoch_checkpoint_file
        )

        # Save model state
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "training_loss": train_loss,
                "transforms": image_transforms,
                "params": {
                    "aspect": aspect,
                    "input_shape": input_shape,
                    "img_sample_mean": img_sample_mean,
                    "img_sample_std": img_sample_std
                }
            },
            epoch_checkpoint_save_path,
        )
        print(f"  Saved checkpoint to {epoch_checkpoint_file}")

        # Track best model
        if (min_val_loss is None or val_loss[0] < min_val_loss):
            if min_val_loss is None:
                improvement = "first validation"
            else:
                improvement = f"improved from {min_val_loss:.4f} to {val_loss[0]:.4f}"

            print(f"  New best model ({improvement})")
            final_model_path = os.path.join(args.output_dir, model_file)
            shutil.copy(epoch_checkpoint_save_path, final_model_path)
            min_val_loss = val_loss[0]

        # Save metrics
        metrics_file = "train-metrics.csv"
        metrics_checkpoint_save_path = os.path.join(
            args.output_dir, metrics_file
        )
        pd.DataFrame(metriclogs).to_csv(metrics_checkpoint_save_path, index=False)

        # Unfreeze backbone if needed
        if (epoch + 1) == args.unfreeze_after:
            print(f"  Unfreezing backbone parameters for subsequent epochs")
            resnet_body = model.module.resnetbody if hasattr(model, 'module') else model.resnetbody
            for p in resnet_body.parameters():
                p.requires_grad = True

    print("\n=== Training Complete ===")
    print(f"Best validation loss: {min_val_loss:.4f}")
    print(f"Model saved to: {os.path.join(args.output_dir, model_file)}")
    print(f"Training metrics saved to: {os.path.join(args.output_dir, metrics_file)}")


if __name__ == "__main__":
    from args import get_train_parser
    parser = get_train_parser()
    train(parser.parse_args())