# Fruit Object Detection using YOLOv8 🍎🍌🍊

An end-to-end computer vision project that trains a YOLOv8 Nano model to accurately detect and classify **apples, bananas, and oranges** from images. This repository includes everything from data preparation and model training to an interactive web interface for running live inference.

## 🌟 Features
- **Automated Data Preparation:** Parses Pascal VOC XML annotations and flawlessly converts them into normalized YOLOv8 `.txt` labels.
- **YOLOv8 Training Pipeline:** Uses the `ultralytics` framework to fine-tune a `yolov8n.pt` model on a custom dataset with an 80/20 train/validation split.
- **High Performance:** Achieves a highly accurate **93.8% mAP50** on the validation set.
- **Interactive Web App:** A clean, easy-to-use Streamlit web interface allowing users to upload images and instantly visualize bounding boxes and confidence scores.

## 📂 Project Structure
- `NoteBook.ipynb`: The core Jupyter Notebook that walks through downloading the Kaggle dataset, converting annotations, training the model, running inference, and evaluating performance metrics.
- `prepare_dataset.py`: A utility Python script used to shuffle, split, and reformat the dataset into the strict directory structure required by YOLOv8.
- `app.py`: The Streamlit web application script for the interactive inference GUI.
- `data.yaml`: The YOLOv8 configuration file pointing to the dataset paths and defining the 3 target classes.
- `fruit_detection/yolov8n_training/weights/best.pt`: The optimal trained model weights.

## 🚀 Installation & Setup

1. **Clone the repository** (if applicable):
   ```bash
   git clone <your-github-repo-url>
   cd VR-ObjectDetection-Project
   ```

2. **Install the required dependencies:**
   Make sure you have Python 3.8+ installed. Then install the required packages:
   ```bash
   pip install ultralytics streamlit opencv-python numpy pillow jupyter
   ```

## 🧠 Usage

### 1. Training the Model
To retrain the model or reproduce the pipeline, open `NoteBook.ipynb` in Jupyter and run the cells sequentially. The notebook will automatically:
- Download the raw Kaggle dataset.
- Prepare the `yolo_dataset` folder.
- Train the YOLOv8n model for 20 epochs.
- Output learning curves and confusion matrices.

### 2. Running the Web App (Inference)
To launch the interactive Streamlit application and test the model on your own images:
1. Open a terminal or command prompt in the project root directory.
2. Run the following command:
   ```bash
   python -m streamlit run app.py
   ```
3. Your browser will automatically open `http://localhost:8501`. Upload any image of fruits to see the model detect them in real time!

## 📊 Performance
Based on the 20-epoch training run on the validation set:
- **mAP50:** 93.8%
- **Precision:** 91.3%
- **Recall:** 88.8%

## 🛠 Built With
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - For state-of-the-art object detection
- [Streamlit](https://streamlit.io/) - For the rapid deployment web framework
- [OpenCV](https://opencv.org/) & [Matplotlib](https://matplotlib.org/) - For image processing and visualization
