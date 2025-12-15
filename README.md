## CIFAR-10 Image Classification Using CNNs

This project implements an end‑to‑end convolutional neural network (CNN) pipeline to classify CIFAR‑10 images (60,000 32×32 color images across 10 classes: Airplane, Car, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck) using TensorFlow/Keras. It includes data exploration, preprocessing, model training (with and without augmentation), evaluation, visualization, and model saving/loading.

### Project Structure
- **`cifar10_classifier.py`**: Main CNN training pipeline implemented as a `CIFAR10Classifier` class plus a `main()` entry point.
- **`Project 2 - CiFAR-10 Images Classification Using CNNs.ipynb`**: Jupyter notebook version (interactive exploration and experimentation).
- **`requirements.txt`**: Python dependencies for running the project.

### Key Features
- **Data handling**: Loads CIFAR‑10 via `tf.keras.datasets.cifar10`, explores sample images and class distribution.
- **Preprocessing**: Normalizes pixel values and one‑hot encodes labels.
- **Model architecture**: Deep CNN with three convolutional blocks (Conv2D + MaxPooling + Dropout) and fully connected layers with Dropout regularization.
- **Training modes**:
  - **Basic training** using the raw training set.
  - **Augmented training** using `ImageDataGenerator` (random rotations, shifts, flips, zoom).
- **Evaluation & visualization**:
  - Accuracy/loss curves over epochs.
  - Confusion matrix heatmap (via `seaborn`).
  - Grid of sample predictions with correct (green) vs incorrect (red) labels.
- **Model persistence**:
  - Saves models under `saved_models/` (e.g. `cifar10_basic_model.h5`, `cifar10_augmented_model.h5`).
  - Utility to load a saved model later.

### Requirements
- **Python**: 3.9+ (recommended)
- **Core libraries** (installed via `requirements.txt`):
  - TensorFlow (Keras API)
  - NumPy
  - Pandas
  - Matplotlib
  - Seaborn
  - scikit‑learn

### Installation
1. **Clone or download** this project into a local directory.
2. (Optional but recommended) **Create and activate a virtual environment**:

```bash
python -m venv .venv
source .venv/bin/activate        # on macOS/Linux
# .venv\Scripts\activate         # on Windows PowerShell
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

### Running the Script
From the project directory, run:

```bash
python cifar10_classifier.py
```

The script will:
- Load and explore the CIFAR‑10 dataset (including sample visualizations).
- Preprocess images/labels.
- Build and train a CNN **without augmentation** (basic training).
- Evaluate the basic model, showing:
  - Test loss and accuracy.
  - Training/validation curves.
  - Confusion matrix and prediction visualizations.
- Save the basic model as `saved_models/cifar10_basic_model.h5`.
- Rebuild and train a CNN **with data augmentation**.
- Evaluate the augmented model and save it as `saved_models/cifar10_augmented_model.h5`.
- Run an example prediction on a single test image and display it with the predicted label and confidence.

Note: The script opens several matplotlib figures; if you are running in a non‑notebook environment, make sure GUI backends are available or adjust plotting calls as needed.

### Using the Jupyter Notebook
To experiment interactively:

```bash
jupyter notebook "Project 2 - CiFAR-10 Images Classification Using CNNs.ipynb"
```

The notebook mirrors and expands on the script’s steps, allowing you to:
- Modify hyperparameters (e.g. learning rate, batch size, number of epochs).
- Adjust the CNN architecture.
- Try different data augmentation strategies.

### Customization
- **Model architecture**: Edit `build_model()` in `cifar10_classifier.py` to change convolutional layers, filters, or dense layers.
- **Training parameters**: Modify `train_model()` and `train_with_augmentation()` arguments (epochs, batch size, validation split).
- **Callbacks**: Adjust or extend callbacks (e.g. different monitor metrics, learning rate schedulers).
- **Saving models**: Change filenames or directory in `save_model()` if you want a different layout.

### Dataset
The CIFAR‑10 dataset is automatically downloaded by `tf.keras.datasets.cifar10.load_data()` on first run and cached locally. No manual download is required.


