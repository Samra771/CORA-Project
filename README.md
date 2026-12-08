# Cora GCN Explorer | Graph Neural Networks & ONNX Deployment

An end-to-end deep learning application for node classification on the Cora citation network using a Graph Convolutional Network (GCN).

The project integrates PyTorch Geometric, ONNX Runtime, FastAPI, and Streamlit to deliver an interactive graph machine learning application deployed on the cloud.


## 🚀 Live Demo & API

- **Interactive Web Application:** [Cora GCN Explorer](https://cora-project-2uqq9sbrw96wk2cnggs5aw.streamlit.app/)
- **Backend API:** [FastAPI on Render](https://cora-project-p6f6.onrender.com/)
- **Interactive API Documentation:** [Swagger UI](https://cora-project-p6f6.onrender.com/docs)
- **API Health Check:** [Check Backend Status](https://cora-project-p6f6.onrender.com/health)
- **Model Information:** [GCN Model Metadata](https://cora-project-p6f6.onrender.com/info)

> Note: The backend is hosted on Render's free tier and may
> experience a cold-start delay after periods of inactivity.


## Project Overview

The objective of this project is to classify scientific publications into seven research categories using both node-level features and the structural information of a citation network.

Unlike traditional machine learning approaches that treat observations independently, Graph Neural Networks leverage relationships between connected nodes through message passing.

This project demonstrates the complete graph machine learning lifecycle, including model development, ONNX export, optimized inference, REST API development, frontend integration, and cloud deployment.

## Key Features

- Graph Convolutional Network for node classification
- Graph-based deep learning using PyTorch Geometric
- Model export to ONNX format
- CPU-based inference using ONNX Runtime
- Classification of real Cora citation network nodes
- Custom graph generation and classification
- Interactive class probability visualizations
- Raw model logits visualization
- REST API development using FastAPI
- Input validation using Pydantic
- Interactive Streamlit dashboard
- API health monitoring and connection retry mechanism
- Independent frontend and backend cloud deployment

## Dataset — Cora Citation Network

The Cora dataset is a benchmark dataset commonly used for graph machine learning and semi-supervised node classification.

Each node represents a scientific publication, while edges represent citation relationships between publications.

| Dataset Property | Value |
|---|---|
| Number of nodes | 2,708 |
| Node feature dimension | 1,433 |
| Number of classes | 7 |
| Node representation | Bag-of-words features |
| Graph type | Citation network |
| Learning task | Node classification |

### Research Categories

| Class ID | Research Topic |
|---|---|
| 0 | Case Based |
| 1 | Genetic Algorithms |
| 2 | Neural Networks |
| 3 | Probabilistic Methods |
| 4 | Reinforcement Learning |
| 5 | Rule Learning |
| 6 | Theory |

## Deep Learning Methodology

### 1. Graph Representation

The citation network is represented through:

- A node feature matrix containing 1,433 features per node.
- An edge index matrix describing graph connectivity.
- Node labels corresponding to scientific research categories.

### 2. Graph Convolutional Network

A GCN learns node representations by aggregating information from neighbouring nodes.

The general graph convolution operation is defined as:

```text
H(l+1) = σ(D̃⁻¹/² Ã D̃⁻¹/² H(l) W(l))
```

Where:

- Ã represents the adjacency matrix with self-loops.
- D̃ represents the corresponding degree matrix.
- H represents node embeddings.
- W represents trainable weight matrices.
- σ represents an activation function.

The learned node representations are used to classify publications into seven research categories.

### 3. ONNX Model Export

The trained PyTorch GCN is exported to the Open Neural Network Exchange (ONNX) format.

ONNX provides a standardized model representation that enables portable deployment and inference across supported runtime environments.

### 4. Model Inference

ONNX Runtime executes the exported GCN model using the CPU Execution Provider.

The model receives:

- Node features
- Graph edge indices

The output logits are transformed into class probabilities using the softmax function. The class with the highest score is selected as the predicted research topic.

## Application Functionality

### Real Cora Papers

Users can enter individual or multiple node indices from the original Cora citation network.

The application returns:

- Predicted research category
- Prediction confidence score
- Probability distribution across all seven classes
- Raw model logits
- Graph statistics

### Custom Graph Classification

Users can construct their own graphs by providing node features and edge indices.

The application also supports random graph generation for demonstrating the model's inference capabilities.

Each node must contain exactly 1,433 input features. If edges are omitted, the API constructs self-loops for each node.

Predictions on custom graphs demonstrate inference functionality and are not necessarily reliable outside the model's training distribution.

## System Architecture

```text
                    User
                      |
                      v
             Streamlit Frontend
              Streamlit Cloud
                      |
                REST API / JSON
                      |
                      v
               FastAPI Backend
                 Render Cloud
                      |
                      v
            Pydantic Input Validation
                      |
             +--------+--------+
             |                 |
         Real Cora         Custom Graph
          Dataset            Input
             |                 |
             +--------+--------+
                      |
                      v
               ONNX Runtime
                CPU Inference
                      |
                      v
          Graph Convolutional Network
                      |
                      v
              Softmax Probabilities
                      |
                      v
            Interactive Predictions
```

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Deep Learning | PyTorch |
| Graph Machine Learning | PyTorch Geometric |
| Model Architecture | Graph Convolutional Network |
| Model Export | ONNX |
| Inference Engine | ONNX Runtime |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Backend Framework | FastAPI |
| Input Validation | Pydantic |
| Application Server | Uvicorn |
| Frontend | Streamlit |
| API Communication | Requests, REST API, JSON |
| Environment Management | Python venv, pip |
| Version Control | Git, GitHub |
| Backend Deployment | Render |
| Frontend Deployment | Streamlit Community Cloud |

## API Documentation

The FastAPI backend provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application homepage |
| GET | `/health` | API health and inference provider status |
| GET | `/info` | Model metadata and input/output information |
| GET | `/docs` | Interactive Swagger documentation |
| POST | `/predict` | Custom graph node classification |
| POST | `/predict/cora_node` | Classification of real Cora nodes |

### Example Request — Cora Node Classification

**Endpoint:** `POST /predict/cora_node`

```json
{
  "node_indices": [0, 10, 100, 500]
}
```

The API returns graph statistics and predictions for the requested nodes, including predicted class IDs, class names, probabilities, and logits.

### Health Check

**Endpoint:** `GET /health`

```json
{
  "status": "healthy",
  "providers": [
    "CPUExecutionProvider"
  ]
}
```

## Project Structure

```text
CORA-Project/
│
├── main.py                  # FastAPI backend
├── streamlit_app.py         # Streamlit frontend
├── simple_gcn_cora.onnx     # Exported GCN model
├── requirements.txt         # Project dependencies
├── data/                    # Cora dataset directory
├── .gitignore               # Git exclusion rules
└── README.md                # Project documentation
```

## Local Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Samra771/CORA-Project.git
cd CORA-Project
```

### 2. Create a Virtual Environment

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the FastAPI Backend

```bash
python -m uvicorn main:app --reload
```

The API documentation is available at:

http://127.0.0.1:8000/docs

### 5. Start the Streamlit Frontend

Open a separate terminal:

```bash
source .venv/bin/activate
python -m streamlit run streamlit_app.py
```

Open the application at:

http://localhost:8501

For local testing, enter the following address in the Streamlit sidebar's API base URL field:

```text
http://127.0.0.1:8000
```

## Cloud Deployment

The application follows a decoupled frontend-backend architecture.

### Backend — Render

- FastAPI REST API
- ONNX Runtime inference
- CPU-based model execution
- Graph input validation
- Cora dataset integration

### Frontend — Streamlit Community Cloud

- Interactive graph classification dashboard
- Real-time API communication
- Probability distribution visualization
- Custom graph generation
- Backend health monitoring

The frontend communicates with the deployed backend through HTTP requests. A retry mechanism is implemented to accommodate potential cold starts on free cloud instances.





## Author

**Samra Sana**

Machine Learning Researcher | Mathematics & Computer Science | Graph Neural Networks | AI & ML Engineering

Interested in bridging mathematical research, graph machine learning, and practical industrial AI applications.

- [LinkedIn](https://www.linkedin.com/in/samra-sana-31aa10255)
- [GitHub](https://github.com/Samra771)

---

*This project demonstrates the integration of graph deep learning, portable model inference, REST API development, interactive visualization, and cloud deployment within an end-to-end machine learning application.*