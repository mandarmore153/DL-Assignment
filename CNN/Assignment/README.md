# Deep Learning Project: Animal Classifier (Horse, Donkey, Zebra)

## Project Overview
This project focuses on building a Convolutional Neural Network (CNN) to classify images of animals into three categories: horse, donkey, and zebra. The model is trained using deep learning techniques and fine-tuned for optimal performance.

## Files in the Repository
- **animal_classifier_horse_donkey_zebra.h5**: Pre-trained model file saved in HDF5 format.
- **fine_tune.ipynb**: Jupyter Notebook for fine-tuning the model.
- **image_classification.py**: Python script for training and testing the CNN model.
- **test.py**: Python script for testing the model on a specific dataset.
- **test1.py**: Additional testing script for experimentation.

## How to Use

### Prerequisites
- Python 3.8 or higher
- Required Python libraries: TensorFlow, NumPy, Matplotlib, etc.

### Steps
1. Clone the repository to your local machine.
2. Install the required dependencies using pip:
   ```bash
   pip install -r requirements.txt
   ```
3. Use the `image_classification.py` script to train the model or load the pre-trained model `animal_classifier_horse_donkey_zebra.h5` for predictions.
4. Fine-tune the model using the `fine_tune.ipynb` notebook if needed.
5. Test the model using `test.py` or `test1.py`.

## Project Structure
- **Model Training**: The CNN model is trained using labeled datasets of horse, donkey, and zebra images.
- **Fine-Tuning**: The model can be fine-tuned to improve accuracy or adapt to new datasets.
- **Testing**: Scripts are provided to test the model's performance on unseen data.

## Future Work
- Expand the dataset to include more animal categories.
- Improve the model's accuracy by experimenting with different architectures.
- Deploy the model as a web application or API for real-time predictions.

<!-- ## License
This project is licensed under the MIT License. See the LICENSE file for details. -->

## Acknowledgments
- TensorFlow and Keras for providing the deep learning framework.
- Open-source datasets for training and testing the model.