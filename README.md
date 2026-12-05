# Urdu Podcast Emotion Analyzer

A Streamlit-based deep learning application for emotion recognition and temporal analysis of Urdu podcast transcripts. The application uses XLM-RoBERTa embeddings and a trained neural network to classify podcast clips into 12 emotion categories.

## Live Application

[Urdu Podcast Emotion Analyzer](https://urdu-podcast-emotion-analyzer-cvgwnmm8gqno3h4ou6lcmf.streamlit.app/)

## Features

- CSV upload and input validation
- Clip-level emotion classification
- Prediction confidence scores
- Emotion distribution visualization
- Five-minute emotion trend analysis
- Clip-level emotion timeline
- Prediction confidence over time
- Emotion-transition heatmap
- Accuracy, Macro-F1 and UAR evaluation
- Confusion matrix and per-class classification metrics
- Human versus predicted emotion comparison
- Downloadable predictions in CSV format
- Cached model loading and batch inference

Evaluation metrics are available when the uploaded CSV contains valid human emotion labels.

## Model Architecture

- **Text Encoder:** XLM-RoBERTa Base
- **Embedding Dimension:** 768
- **Classifier:** Multilayer Perceptron (MLP)
- **Training Method:** Focal loss and class-balanced sampling
- **Training Labels:** Human-annotated emotions
- **Output Classes:** 12

The model was trained using PyTorch on Google Colab. The application uses the exported model weights for CPU-based inference without requiring further training.

## Supported Emotions

Sad, Happy, Disgust, Surprise, Fear, Anger, Contempt, Sarcastic, Neutral, Excited, Sympathetic and Hopeful.

## Input Format

Upload a CSV file containing the following columns:

| Column | Description | Required |
|---|---|---|
| `start_s` | Clip starting time in seconds | Yes |
| `transcript` | Original transcript | Either transcript column |
| `human_transcript` | Corrected transcript | Either transcript column |
| `human_label` | Reference emotion label | Optional |
| `reviewed` | Annotation review status | Optional |
| `segment_id` | Clip identifier | Optional |

## Repository Structure

- `app.py`: Streamlit interface and visualizations
- `inference.py`: Text embedding and prediction pipeline
- `model.json`: Model architecture and configuration
- `weights.npz`: Trained classifier weights
- `requirements.txt`: Python dependencies

## Local Setup

1. Clone the repository:

   `git clone https://github.com/BilalKalyar-200/urdu-podcast-emotion-analyzer.git`

2. Navigate to the project directory:

   `cd urdu-podcast-emotion-analyzer`

3. Install the dependencies:

   `pip install -r requirements.txt`

4. Run the application:

   `streamlit run app.py`

## Technologies

Python, PyTorch, Hugging Face Transformers, Streamlit, Pandas, NumPy and Plotly.

## Limitations

- Predictions are based on text and do not directly capture vocal tone or acoustic information.
- Class imbalance affects emotion classification performance.
- The model was trained on corrected Urdu transcripts.
- Performance on original transcripts has not been validated.
- Prediction confidence does not guarantee classification correctness.

## Data Privacy

No podcast dataset, audio files or human annotations are included in this repository. Only application code, model configuration and trained weights are provided. Users should upload only data they are authorized to process.

Developed as part of the Deep Learning course project, *Emotion, Genre, and Time Trends in Podcasts*.
