import os
from typing import Tuple
import numpy as np
from torch.utils.data import Dataset
from torchvision.io import read_image
from tqdm import tqdm

class ImagesDataset(Dataset):
    """
    Dataset for loading and processing single images.

    This dataset handles loading images from a directory based on filenames
    stored in a DataFrame, and optionally applying transformations.
    """

    def __init__(
        self,
        table,
        images_dir=None,
        transform=None,
    ) -> None:
        """
        Initialize the ImagesDataset.

        Args:
            table (pandas.DataFrame): DataFrame containing image filenames
            images_dir (str, optional): Directory containing the images. Defaults to None.
            transform (callable, optional): Transformation to apply to images. Defaults to None.
        """
        self.table = table
        self.images_dir = images_dir if images_dir else ""
        self.transform = transform

    def __len__(self) -> int:
        return len(self.table)

    def get_image(self, filename):
        """
        Load an image from the filesystem.

        Args:
            filename (str): Filename of the image to load

        Returns:
            torch.Tensor or None: Loaded image tensor or None if loading fails
        """
        image_path = os.path.join(self.images_dir, filename)

        try:
            image = read_image(image_path)
            image = image / 255.0  # convert to float in [0,1]
            return image
        except Exception as e:
            # Log error but don't print unless it's critical - errors will be handled by caller
            return None

    def get_row(self, index):
        """
        Get a row from the dataset's table.

        Args:
            index (int): Index of the row to retrieve

        Returns:
            pandas.Series: Row from the DataFrame
        """
        return self.table.iloc[index]

    def compute_mean_std(self, n=1000, filename='filename'):
        """
        Compute the mean and standard deviation of images in the dataset.

        Args:
            n (int, optional): Number of images to sample. Defaults to 1000.
            filename (str, optional): Column name in the table containing filenames. Defaults to 'filename'.

        Returns:
            tuple: Mean and standard deviation arrays for the image channels

        Raises:
            ValueError: If no valid images are found
        """
        means = np.zeros((3))
        stds = np.zeros((3))
        valid_count = 0
        sample_size = min(len(self.table), n)
        sample_indices = np.random.choice(
            len(self.table), size=sample_size, replace=False
        )
        
        # Process images with progress bar
        for idx in tqdm(sample_indices, desc="Computing image statistics", leave=True):
            row = self.get_row(idx)
            image = self.get_image(row[filename])
            if image is not None:
                means += np.array(image.mean(dim=[1, 2]))
                stds += np.array(image.std(dim=[1, 2]))
                valid_count += 1

        if valid_count == 0:
            raise ValueError("No valid images found for computing mean and std")

        means = means / valid_count
        stds = stds / valid_count
        return means, stds

    def __getitem__(self, index) -> Tuple:
        """
        Get a sample from the dataset.

        Args:
            index (int): Index of the sample to retrieve

        Returns:
            torch.Tensor: Image tensor

        Raises:
            ValueError: If the image cannot be loaded
        """
        row = self.get_row(index)
        image = self.get_image(row["filename"])
        if image is None:
            raise ValueError(f"Failed to load image {row['filename']}")
        if self.transform:
            image = self.transform(image)
        return image

class AnnotationsDataset(ImagesDataset):
    """
    Dataset for loading and processing pairs of images with ranking annotations.

    This dataset extends ImagesDataset to handle paired images with labels
    indicating their relative ranking.
    """

    def __init__(
        self,
        table,
        images_dir=None,
        transform=None,
    ) -> None:
        """
        Initialize the AnnotationsDataset.

        Args:
            table (pandas.DataFrame): DataFrame containing image pairs and labels
            images_dir (str, optional): Directory containing the images. Defaults to None.
            transform (callable, optional): Transformation to apply to images. Defaults to None.
        """
        super().__init__(table, images_dir, transform)

    def __getitem__(self, idx):
        """
        Get a sample from the dataset consisting of an image pair and label.

        Args:
            idx (int): Index of the sample to retrieve

        Returns:
            tuple: A tuple containing (image1, image2, label)

        Raises:
            ValueError: If either image cannot be loaded
        """
        row = self.get_row(idx)
        image1 = self.get_image(row['filename_1'])
        if image1 is None:
            raise ValueError(f"Failed to load image1 {row['filename_1']}")

        image2 = self.get_image(row['filename_2'])
        if image2 is None:
            raise ValueError(f"Failed to load image2 {row['filename_2']}")

        label = row['label']

        if self.transform:
            image1 = self.transform(image1)
            image2 = self.transform(image2)

        return image1, image2, label
