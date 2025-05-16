"""
Command line argument definitions for SRE model.

This module centralizes the argument definitions for both the CLI
and the standalone scripts to ensure consistency.
"""

import argparse


def add_train_args(parser):
    """Add training arguments to parser."""
    parser.add_argument(
        "--output-dir", 
        type=str, 
        required=True,
        help="Directory to save model output files"
    )
    parser.add_argument(
        "--images-dir", 
        type=str, 
        required=True,
        help="Directory containing training images"
    )
    parser.add_argument(
        "--annotations-file", 
        type=str, 
        required=True,
        help="CSV file with image pairs and ranking labels"
    )
    parser.add_argument(
        "--num-workers", 
        type=int, 
        default=4,
        help="Number of worker threads for data loading"
    )
    parser.add_argument(
        "--gpu", 
        type=int, 
        default=0,
        help="GPU device ID to use for training"
    )
    parser.add_argument(
        "--train-fraction", 
        type=float, 
        default=0.8, 
        help="Fraction of data to use for training"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=20, 
        help="Number of training epochs"
    )
    parser.add_argument(
        "--lr", 
        type=float, 
        default=0.01, 
        help="Learning rate"
    )
    parser.add_argument(
        "--unfreeze-after", 
        type=int, 
        default=2,
        help="Number of epochs after which to unfreeze model backbone"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=64,
        help="Batch size for training"
    )
    parser.add_argument(
        "--random-seed", 
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--input-size", 
        type=int, 
        default=480,
        help="Image input size to model"
    )
    parser.add_argument(
        "--num-image-stats", 
        type=int, 
        default=1000,
        help="Number of images to compute mean/stdev"
    )
    
    return parser


def add_predict_args(parser):
    """Add prediction arguments to parser."""
    parser.add_argument(
        "--model-file", 
        type=str, 
        required=True,
        help="Path to trained model file (.pth)"
    )
    parser.add_argument(
        "--output-file", 
        type=str, 
        required=True,
        help="Path to save prediction results"
    )
    parser.add_argument(
        "--images-dir", 
        type=str, 
        default=None,
        help="Directory containing images to predict (optional, if missing then image filenames must be absolute paths)"
    )
    parser.add_argument(
        "--images-file", 
        type=str, 
        required=True,
        help="CSV file with list of images to predict"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=64,
        help="Batch size for prediction"
    )
    parser.add_argument(
        "--num-workers", 
        type=int, 
        default=4,
        help="Number of worker threads for data loading"
    )
    parser.add_argument(
        "--gpu", 
        type=int, 
        default=0,
        help="GPU device ID to use for prediction"
    )
    
    return parser


def get_train_parser():
    """Create a parser with training arguments."""
    parser = argparse.ArgumentParser(description="SRE model training")
    return add_train_args(parser)


def get_predict_parser():
    """Create a parser with prediction arguments."""
    parser = argparse.ArgumentParser(description="SRE model prediction")
    return add_predict_args(parser)