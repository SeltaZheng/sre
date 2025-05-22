import os
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from modules import RankNetModule
from datasets import ImagesDataset

def load_model(model_file):
    """
    Load a trained SRE model from a checkpoint file.

    Args:
        model_file (str): Path to the saved model checkpoint (.pth file)

    Returns:
        torch.nn.Module: Loaded model ready for inference
    """
    # GPU not supported for prediction
    device = torch.device("cpu")
    print(f"Device: {device}")

    with open(model_file, "rb") as f:
        checkpoint = torch.load(f, map_location=device, weights_only=False)
        params = checkpoint["params"]
        model = RankNetModule(
            input_shape=(3, params["input_shape"][0], params["input_shape"][1]),
            transforms=checkpoint["transforms"],
            truncate=2,
        )
        model = torch.nn.DataParallel(
            model,
            device_ids=[0],
        )
        model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()
    return model.to(device)

def predict(image, model):
    """
    Generate a streamflow score prediction for a single image.

    Args:
        image (torch.Tensor or numpy.ndarray): Input image to predict
        model (torch.nn.Module): Trained SRE model

    Returns:
        dict: Dictionary containing the prediction score
    """
    if not isinstance(image, torch.Tensor):
        image = torch.tensor(image)

    transformed_image = model.module.transforms['eval'](image)
    output = model.module.forward(transformed_image.unsqueeze(0))
    pred = output.detach().cpu().numpy()

    return {"score": pred.item()}

def transform(args):
    """
    Process a set of images and generate streamflow score predictions.

    Args:
        args: ArgumentParser object containing prediction parameters

    Returns:
        pandas.DataFrame: DataFrame with original image data and predicted scores
    """
    print("=== SRE Model Prediction ===")
    print(f"Model file: {args.model_file}")
    print(f"Images directory: {args.images_dir if args.images_dir else 'Not specified (using absolute paths)'}")
    print(f"Images file: {args.images_file}")
    print(f"Output file: {args.output_file}")

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")

    # Load the image list
    print("Loading image list...")
    df = pd.read_csv(args.images_file)
    df["score"] = np.nan
    print(f"Found {len(df)} images for prediction")

    # Create dataset
    ds = ImagesDataset(df, args.images_dir)

    # Load model
    print("Loading model...")
    model = load_model(args.model_file)
    model.eval()

    # Generate predictions
    print("\n=== Starting Prediction ===")
    start_time = time.time()
    with torch.no_grad():
        for idx, image in tqdm(enumerate(ds), total=len(ds), desc="Predicting"):
            pred = predict(image, model)
            df.at[idx, "score"] = pred["score"]

    prediction_time = time.time() - start_time
    print(f"\nPrediction complete: {len(df)} images processed in {prediction_time:.2f}s ({len(df)/prediction_time:.2f} images/sec)")

    return df

if __name__ == "__main__":
    from args import get_predict_parser
    parser = get_predict_parser()
    args = parser.parse_args()

    try:
        # Run prediction
        results = transform(args)

        # Save results
        print(f"\nSaving predicted scores to {args.output_file}")
        results.to_csv(args.output_file, index=False)
        print(f"Results saved successfully ({len(results)} records)")

        # Print summary statistics
        if len(results) > 0 and "score" in results.columns:
            print("\n=== Prediction Summary ===")
            print(f"Mean score: {results['score'].mean():.4f}")
            print(f"Min score: {results['score'].min():.4f}")
            print(f"Max score: {results['score'].max():.4f}")
            print(f"Std dev: {results['score'].std():.4f}")

        print("\n=== Complete ===")
    except Exception as e:
        print("\n=== Error ===")
        print(f"An error occurred during prediction: {e}")
        raise
