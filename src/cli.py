#!/usr/bin/env python3
"""
Streamflow Rank Estimation (SRE) model CLI
"""
import argparse
import sys
from train import train
from predict import transform
from args import add_train_args, add_predict_args

def main():
    """Main entry point for the SRE CLI"""
    parser = argparse.ArgumentParser(
        description="Streamflow Rank Estimation (SRE) model CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Create subparsers for different commands
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    subparsers.required = True

    # Train command
    train_parser = subparsers.add_parser("train",
                                        help="Train the SRE model",
                                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    train_parser = add_train_args(train_parser)

    # Predict command
    predict_parser = subparsers.add_parser("predict",
                                          help="Run predictions with a trained model",
                                          formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    predict_parser = add_predict_args(predict_parser)

    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "predict":
        results = transform(args)
        print(f"Saving predicted scores to {args.output_file}")
        results.to_csv(args.output_file, index=False)
        print("Prediction complete")
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()