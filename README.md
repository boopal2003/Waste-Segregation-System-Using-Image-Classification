# Waste Segregation Using Image Classification

Image classifiers that sort waste into **food waste** and **metal cans**, built as the vision component of a robotic waste-segregation system. Three approaches are compared: a custom CNN, CNN features + SVM, and VGG16 transfer learning.

**Best result:** VGG16 transfer learning, **up to 98.3% validation accuracy**.

---

## Dataset
- **Source:** [Waste Segregation Image Dataset (Kaggle)](https://www.kaggle.com/datasets/aashidutt3/waste-segregation-image-dataset), `Robotics_Dataset` folder
- **Classes (2):** `food_waste`, `metal_cans`
- **Split:** 10,736 training images, 298 test images (used as the validation set)
- **Preprocessing:** resized to 256 × 256, pixel values scaled to [0, 1]

## Approaches
| Notebook | Model |
|---|---|
| `CNN.ipynb` | Custom CNN: 3 Conv2D blocks (32 → 64 → 128 filters) with BatchNorm and MaxPooling, Dense 128 → 64, sigmoid output |
| `SVM.ipynb` | The same CNN trained for 10 epochs, then its outputs used as features for a linear SVM (scikit-learn `SVC`) |
| `Using_VGG16.ipynb` | VGG16 pre-trained on ImageNet (frozen) + Dense 4096 → 4096 with dropout, sigmoid output |

All models use binary cross-entropy and the Adam optimizer.

## Results (validation set, 298 images)
| Approach | Validation accuracy | Notes |
|---|---|---|
| **VGG16 transfer learning** | **98.3% best**, 95.0% final (15 epochs) | Best and most stable |
| Custom CNN (end-to-end) | 94.0% best, 91.6% final (10 epochs) | Measured in the SVM notebook's CNN training run |
| CNN features + linear SVM | 76.8% | Lower than the CNN alone (see notes) |

`CNN.ipynb` contains the model and training code, but its saved outputs come from an experimental run on a small sample, so no number is reported from it.

### Notes
- Pre-trained ImageNet features (VGG16) generalize best with this amount of data.
- In `SVM.ipynb`, features and labels are read from a shuffled dataset in two separate passes, so they may not line up. That likely explains why the SVM scores below the CNN it is built on. Reading features and labels in one pass would fix it.
- Each model has a single sigmoid output: a score above 0.5 means `metal_cans`, otherwise `food_waste`.

## Run
The notebooks were written for Google Colab with a GPU.
1. Put your Kaggle API token (`kaggle.json`) in the Colab working directory (needed for the dataset download cell).
2. Open a notebook in Colab and run all cells.

Do not commit `kaggle.json`: it contains your personal API key.

## Tech stack
Python · TensorFlow / Keras · VGG16 · scikit-learn · NumPy · Matplotlib · Google Colab

## License
[MIT](LICENSE)
