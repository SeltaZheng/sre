# Streamflow Rank Estimation (SRE) Model

This repo contains the source code for the Streamflow Rank Estimation (SRE) model, which is a deep learning model designed to estimate streamflow using timelapse imagery. The model is built using PyTorch and can be run on any system with or without a GPU.

This model has been integrated into the [USGS Flow Photo Explorer](https://www.usgs.gov/apps/ecosheds/fpe/), a cloud-based machine learning platform for training the model and running predictions on large image datasets from multiple users.

Background information on the model development can be found in:

> Goodling, P., Fair, J., Gupta, A., Walker, J., Dubreuil, T., Hayden, M., and Letcher, B. (2025). *A low-cost approach to monitoring streamflow dynamics in small, headwater streams using timelapse imagery and a deep learning model.* EGUsphere [preprint]. https://doi.org/10.5194/egusphere-2025-1186

> Gupta, A., Chang, T., Walker, J., and Letcher, B. (2022). *Towards Continuous Streamflow Monitoring with Time-Lapse Cameras and Deep Learning.* In ACM SIGCAS/SIGCHI Conference on Computing and Sustainable Societies (COMPASS) (COMPASS '22). Association for Computing Machinery, New York, NY, USA, 353–363. https://doi.org/10.1145/3530190.3534805

### Guidance for Use

This model was developed to support low-cost monitoring of relative streamflow using timelapse imagery captured by off-the-shelf hardware. Specifically, it was designed to be used with images captured by any commercially available trail camera that supports timelapse mode.

Required inputs to the model include:

1. **Timelapse images** taken from a fixed vantage point of a stream or river. Ideal view is looking upstream with the bank-full width in the field of view. We recommend at least 1 year of images collected at hourly or 15-minute intervals. Night-time images are usually excluded due to their lower quality. The image files must be in JPG format.
2. **Annotations** of image pairs that show the relative streamflow between the two images. The annotations are used to train the model to predict the relative streamflow between new images. We recommend at least 1000 annotations for model training. See details below for information on the annotation data format.

For more information about field methods for image capture and annotation, see the [USGS Flow Photo Explorer](https://www.usgs.gov/apps/ecosheds/fpe/) documentation.

### Authors

This software was developed by the following individuals. Please contact the lead author for any questions, comments, or issues.

- Jeffrey Walker, Walker Environmental Research (USGS contractor) (jdwalker@contractor.usgs.gov, ORCiD: [0000-0003-1923-6550](https://orcid.org/0000-0003-1923-6550))
- Amrita Gupta, Microsoft AI for Good Lab
- Jennifer Fair, USGS Eastern Ecological Science Center
- Phillip Goodling, USGS Earth System Processes Division
- Benjamin Letcher, USGS Eastern Ecological Science Center (Emeritus)

### Citation

Please use the following citation when using this software:

Walker, J.D., Gupta, A., Fair, J.B., Goodling, P.J., and Letcher, B.A., 2025, Streamflow Rank Estimation (SRE) Model: U.S. Geological Survey software release, [https://doi.org/10.5066/P1YSANVM](https://doi.org/10.5066/P1YSANVM).

## Installation

### Setting Up a Virtual Environment

The SRE model requires Python 3.9. If the version of python installed on your system is not 3.9, then use `pyenv` or `conda` to install it. Then set up a virtual environment and install the package, which will also install the dependencies (see `setup.py`), or install the dependencies manually using the `requirements.txt` file.

#### Using `venv`

If you already have python 3.9 installed, then create the virtual environment using `venv`:

```bash
python -m venv venv
venv\Scripts\activate.bat # windows cmd.exe
venv\Scripts\Activate.ps1 # windows powershell
source myvenv/bin/activate # linux/macos
```

#### Using `pyenv`

```bash
pyenv install 3.9
pyenv virtualenv 3.9 sre
pyenv local sre
```

#### Using `conda`

```bash
conda create -n sre python=3.9
conda activate sre
```

### SRE Package Installation

Once the virtual environment is set up, you can install SRE as a package, which will install the dependencies and also provide access to the `sre` command:

```bash
pip install -e .
```

### Manual Installation

If you do not wish to use the `sre` command and instead run the model scripts directly, you can install the dependencies manually using the `requirements.txt` file instead:

```bash
pip install -r requirements.txt
```

### GPU Support

Model training can be performed on a GPU if one is available. If no GPU is available, the model will run on the CPU. To enable GPU support, the `pytorch-cuda` package must be installed via conda.

```sh
conda install pytorch-cuda=11.7 -c pytorch -c nvidia
```

## Usage

The SRE model can be run directly from the command line using the `sre` command (see below for instructions on running the model scripts directly without the `sre` command):

### Training

Use the `train` command to train the model:

```bash
sre train --help # for more information
sre train \
  --images-dir /path/to/images \
  --annotations-file /path/to/annotations.csv \
  --output-dir /path/to/output
```

The images directory contains the timelapse image files (JPG). The annotations file is a CSV file with image pairs and ranking labels. This file must contain the following columns (additional columns are allowed, and will be ignored):

- `filename_1`: Path to first image (relative to images-dir)
- `filename_2`: Path to second image (relative to images-dir)
- `label`: Label indicating which image has higher flow (1 if `filename_1` has higher apparent flow, -1 if `filename_2` has higher apparent flow, or 0 if they show about the same)

The annotations file can contain duplicates of each image pair where the two images are swapped and the label is inverted. This is not required, but improves the speed of training.

After training is complete, the output directory will contain the following files:

- `model.pth`: Best model based on validation loss
- `train-args.json`: Training arguments/parameters
- `train-metrics.csv`: Training and validation metrics by epoch
- `checkpoints/epoch_XX.pth`: Model checkpoints for each epoch

The runtime for the training process will depend on the size of the annotation dataset, the number of epochs, and whether a GPU is available. If no GPU is available, a typical training run of 20 epochs with 1,000 annotations can take approximately 2-4 hours. With a GPU, this run would take approximately 1 hour.

### Prediction

A trained model can be used to predict streamflow for a new set of images using the `predict` command:

```bash
sre predict --help # for more information
sre predict \
  --model-file /path/to/output/model.pth \
  --images-dir /path/to/images \
  --images-file /path/to/images.csv \
  --output-file /path/to/output/predictions.csv
```

The model file contains the model weights generated by the output of the training process (`model.pth`). The images directory contains the timelapse image files (JPG) and the images file is a CSV file containing a list of images to predict.

The images file must contain the following column (additional columns are allowed, and will be ignored):

- `filename`: Path to each image (relative to images directory)

The output file will contain all original columns from the images file plus one new column (if the file already has a `score` column, it will be overwritten):

- `score`: Predicted flow score for each image

The runtime for the prediction process will depend on the number of images. A typical prediction run of 10,000 images takes approximately 1 hour. Note that unlike training, the prediction process is only designed to be run on a CPU (GPU support is not currently available for prediction).

### Alternative Usage (without `sre` command)

If the `sre` command is not available, the training and prediction scripts can be run directly using the same arguments as the `sre` command:

```bash
python src/train.py \
  --images-dir /path/to/images \
  --annotations-file /path/to/annotations.csv \
  --output-dir /path/to/output

python src/predict.py \
  --model-file /path/to/output/model.pth \
  --images-dir /path/to/images \
  --images-file /path/to/images.csv \
  --output-file /path/to/output/predictions.csv
```

All input arguments and path handling described above apply to these direct script calls as well.

## Example Dataset

The repo includes an example dataset from the West Brook watershed in central Massachusetts. The images and data files can be found in the `data/west_brook` directory.

This dataset includes 266 timelapse images taken during September 2021 at hourly intervals from 9am to 4pm. The images are located in the `data/west_brook/images` directory.

An annotations file is located in `data/west_brook/annotations.csv`, and provides labelled image pairs that can be used to train the model.

The images file (`data/west_brook/images.csv`) includes the timestamp and observed flow of each image based on a measurements from a traditional streamflow gage. These observed flows are provided for evaluation of the model predictions.

Both the annotation and images CSV files include the timestamp and observed flow of each image based on a measurements from a traditional streamflow gage. These columns are not used directly by `sre` for training or prediction, but can be used to post-process and evaluate the model outputs (i.e., plot a timeseries of predicted scores or a scatter plot of predicted score and observed flow).

The model can be trained using the `annotations.csv` file from the example dataset using the following command:

```bash
sre train \
  --images-dir data/west_brook/images \
  --annotations-file data/west_brook/annotations.csv \
  --output-dir data/west_brook/output
```

After training, the model output file (`model.pth`) can be used to predict streamflow for all images in the `images.csv` file using the following command:

```bash
sre predict \
  --model-file data/west_brook/output/model.pth \
  --images-dir data/west_brook/images \
  --images-file data/west_brook/images.csv \
  --output-file data/west_brook/output/predictions.csv
```

## License

See [LICENSE.md](LICENSE.md) for details.

## Disclaimer

See [DISCLAIMER.md](DISCLAIMER.md) for details.
