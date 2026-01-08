# streamlit_ml_qa.py

import streamlit as st
from transformers import pipeline

# --------------------------
# Load span-based QA model (BERT)
# --------------------------
@st.cache_resource
def load_qa_model():
    return pipeline(
        "question-answering",
        model="bert-large-uncased-whole-word-masking-finetuned-squad",
        device=-1  # CPU; use device=0 for GPU
    )

qa = load_qa_model()

# --------------------------
# Full Machine Learning context
# --------------------------
context = """
Machine Learning (ML) is a branch of Artificial Intelligence (AI) focused on building systems that can learn from data 
and improve their performance over time without being explicitly programmed. ML is widely used in applications such as 
image recognition, natural language processing, recommendation systems, autonomous vehicles, fraud detection, and predictive analytics.

ML can be broadly categorized into three main types: Supervised Learning, Unsupervised Learning, and Reinforcement Learning.

Supervised Learning involves training a model on labeled data. Each input has a corresponding correct output, and the model 
learns the mapping between inputs and outputs to make predictions on new, unseen data. Common tasks include regression, 
which predicts continuous values, and classification, which predicts discrete categories. Examples include predicting 
house prices, detecting spam emails, and medical diagnosis.

Unsupervised Learning involves working with unlabeled data to find hidden patterns, clusters, or structures. Common techniques 
include clustering (like K-Means or DBSCAN) and dimensionality reduction (like PCA or t-SNE). Examples include customer 
segmentation, anomaly detection, and market basket analysis.

Reinforcement Learning (RL) involves an agent interacting with an environment to maximize cumulative rewards. The agent 
takes actions, receives feedback in the form of rewards or penalties, and learns an optimal strategy over time. 
Applications include game AI (like AlphaGo), robotics, autonomous vehicles, and recommendation systems.

Deep Learning is a subset of ML that uses neural networks with multiple layers (deep neural networks) to automatically learn 
features and patterns from large amounts of data. Common architectures include Convolutional Neural Networks (CNNs) for image 
tasks, Recurrent Neural Networks (RNNs) and Transformers for sequential data, and Generative Adversarial Networks (GANs) for 
image generation and synthesis.

Natural Language Processing (NLP) is a branch of ML that focuses on understanding, processing, and generating human language. 
Key tasks include text classification, sentiment analysis, named entity recognition (NER), machine translation, question answering, 
and summarization. Modern NLP often uses transformer-based models such as BERT, GPT, and T5.

Computer Vision is a field of ML concerned with understanding and analyzing visual data. Tasks include image classification, object 
detection, image segmentation, facial recognition, and video analysis. CNNs are commonly used for these tasks.

Feature Engineering is the process of selecting, transforming, and creating variables (features) from raw data to improve model 
performance. Proper feature engineering can significantly boost the accuracy of ML models.

Model Evaluation involves testing how well a model performs on unseen data. Common metrics include accuracy, precision, recall, 
F1-score, ROC-AUC for classification, and mean squared error or R-squared for regression.

Overfitting occurs when a model learns the training data too well, including noise, and performs poorly on new data. Underfitting 
occurs when the model is too simple to capture patterns in the data. Techniques like cross-validation, regularization, dropout, 
and more training data help address these issues.

Hyperparameter Tuning involves selecting the best configuration of parameters that are not learned from data but control the learning 
process. Examples include learning rate, number of layers, batch size, and regularization strength. Techniques like Grid Search 
and Random Search are commonly used.

Ensemble Learning combines multiple models to improve predictive performance. Techniques include Bagging (e.g., Random Forests), 
Boosting (e.g., XGBoost, AdaBoost), and Stacking.

Time Series Analysis focuses on sequential data and predicting future values. Techniques include ARIMA, LSTM networks, and Prophet.

Clustering is an unsupervised technique to group similar data points together. Common algorithms include K-Means, Hierarchical 
Clustering, and DBSCAN.

Dimensionality Reduction is used to reduce the number of features while retaining essential information. PCA, t-SNE, and UMAP 
are popular techniques.

Anomaly Detection identifies unusual patterns or outliers in data. Applications include fraud detection, network security, and 
manufacturing defect detection.

Recommender Systems suggest items to users based on their preferences and behavior. Techniques include collaborative filtering, 
content-based filtering, and hybrid methods.

Gradient Descent is an optimization algorithm used to minimize a loss function in ML models. Variants include Stochastic Gradient 
Descent (SGD), Mini-Batch Gradient Descent, and Adam optimizer.

Regularization techniques such as L1 (Lasso) and L2 (Ridge) help prevent overfitting by penalizing large weights in models.

Activation Functions in neural networks introduce non-linearity. Common functions include Sigmoid, ReLU, Leaky ReLU, and Softmax.

Loss Functions measure the difference between predicted and actual values. Examples include Cross-Entropy Loss for classification 
and Mean Squared Error (MSE) for regression.

Transfer Learning allows using a pre-trained model on a new but related task. This saves time and data while improving performance.

Data Preprocessing includes handling missing values, encoding categorical variables, scaling features, and normalizing data.

Batch Normalization is used to stabilize and accelerate neural network training by normalizing layer inputs.

Early Stopping halts training when the model stops improving on validation data, preventing overfitting.

Attention Mechanisms in deep learning allow models to focus on important parts of input data. Transformers heavily rely on attention 
for sequence modeling tasks.

Explainable AI (XAI) involves making ML models transparent and interpretable to understand predictions and build trust.

Ethical AI considers fairness, bias, privacy, and accountability when building and deploying ML models.

Popular ML Libraries include scikit-learn, TensorFlow, PyTorch, Keras, XGBoost, LightGBM, and Hugging Face Transformers.

ML Pipelines are workflows for data ingestion, preprocessing, model training, evaluation, and deployment.

Cross-Validation is a technique to validate models on multiple splits of data to get robust performance estimates.

Hyperparameter Optimization tools include Optuna, Hyperopt, and Ray Tune.

ML Deployment involves moving trained models into production using APIs, cloud services, or edge devices.

Cloud Platforms for ML include AWS SageMaker, Google Cloud AI Platform, and Azure Machine Learning.

Model Monitoring ensures that deployed models maintain performance over time, handling concept drift and data changes.
"""

# --------------------------
# Predefined "Define..." questions
# --------------------------
questions = [
    "Define Machine Learning",
    "Define Supervised Learning",
    "Define Unsupervised Learning",
    "Define Reinforcement Learning",
    "Define Deep Learning",
    "Define Natural Language Processing (NLP)",
    "Define Computer Vision",
    "Define Feature Engineering",
    "Define Model Evaluation",
    "Define Overfitting",
    "Define Underfitting",
    "Define Hyperparameter Tuning",
    "Define Ensemble Learning",
    "Define Time Series Analysis",
    "Define Clustering",
    "Define Dimensionality Reduction",
    "Define Anomaly Detection",
    "Define Recommender Systems",
    "Define Gradient Descent",
    "Define Regularization",
    "Define Activation Functions",
    "Define Loss Functions",
    "Define Transfer Learning",
    "Define Data Preprocessing",
    "Define Batch Normalization",
    "Define Early Stopping",
    "Define Attention Mechanisms",
    "Define Explainable AI (XAI)",
    "Define Ethical AI",
    "Define ML Pipelines",
    "Define Cross-Validation",
    "Define ML Deployment",
    "Define Model Monitoring",
    "Define Cloud Platforms for ML"
]

# --------------------------
# Streamlit App
# --------------------------
st.set_page_config(page_title="Machine Learning QA", layout="wide")
st.title("Machine Learning Question Answers")

st.write("Select a question from the dropdown below and click 'Show Answer' to get the answer:")

# Dropdown
selected_question = st.selectbox("Select a question:", questions)

# Button to get answer
if st.button("Show Answer"):
    with st.spinner("Fetching answer..."):
        result = qa(question=selected_question, context=context)
        st.subheader("Answer:")
        st.write(result['answer'])
        st.caption(f"Confidence Score: {result['score']:.2f}")
