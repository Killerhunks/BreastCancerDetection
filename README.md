# Breast Cancer Detection from Histology Images

Classifies breast tissue microscope images from the BreaKHis dataset as benign or malignant. The notebook compares a CNN built from scratch with four ImageNet pretrained models, and handles class imbalance with class weights and a custom focal loss.

## Results

| Model | Result |
|---|---|
| **MobileNet**, ImageNet weights | **97.5% test accuracy** |
| ResNet50, ImageNet weights, frozen base | 94.9% test accuracy |
| EfficientNetB0, last 50 layers fine tuned, focal loss and class weights | about 93% validation accuracy, validation AUC 0.98 |
| VGG16, ImageNet weights | 55.3% test accuracy |
| CNN from scratch | 61% test accuracy, only by predicting every image as malignant (ROC AUC 0.50) |

![Train and validation accuracy per model](assets/model_accuracy.png)

What this shows:

- Transfer learning wins by a wide margin with about 7,500 training images.
- Accuracy alone can mislead. The scratch CNN looks like 61% but never predicts benign, and its ROC AUC of 0.50 gives that away.
- Pretrained models don't all transfer equally well: VGG16 barely learned in 10 epochs.

## Caveat

The split is made image by image inside each patient's folder, so images from the same patient can appear in both the training and test sets. That makes these scores optimistic. A patient level split is the stricter test, and it's the next thing to run.

## Pipeline

- **Split**: 70% train, 20% validation, 10% test, per magnification folder
- **Augmentation**: rotation, shifts, flips and zoom
- **Models**: scratch CNN, ResNet50, MobileNet, VGG16, EfficientNetB0
- **Imbalance**: class weights and a custom focal loss
- **Training**: early stopping, and learning rate reduction when validation loss stalls
- **Metrics**: accuracy, ROC AUC, F1 score and classification reports

## Run it

1. Download the BreaKHis dataset and point the dataset paths in the notebook at it. The first cells can split it for you.
2. Install the dependencies:
   ```bash
   pip install tensorflow scikit-learn matplotlib
   ```
3. Open `BreastCanerDetection.ipynb` and run the cells in order.

## Tech

Python, TensorFlow and Keras, scikit-learn, Matplotlib
