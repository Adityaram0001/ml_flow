# Phase 4: MLflow Projects - Q&A Guide

## Project Structure

### Q1: What is an MLflow Project and why use it?
**A:** An MLflow Project is a format for packaging data science code in a reusable and reproducible way.

**Why use Projects:**
- ✅ **Reproducibility:** Exact same environment every time
- ✅ **Reusability:** Share code easily across team
- ✅ **Parameters:** Run with different configurations
- ✅ **Workflow automation:** Chain multiple steps together

**Without Projects:** "It works on my machine!" syndrome  
**With Projects:** Works identically everywhere

### Q2: What are the components of an MLflow Project?
**A:**
```
my_project/
├── MLproject          # Project specification (required)
├── conda.yaml         # Environment dependencies
├── train.py          # Entry point script
├── evaluate.py       # Another entry point
└── requirements.txt   # Alternative to conda.yaml
```

**Key file: `MLproject`** - Defines how to run the project

### Q3: What does an MLproject file look like?
**A:**
```yaml
name: CustomerChurnPrediction

# Python environment
python_env: python_env.yaml
# OR use Conda
# conda_env: conda.yaml
# OR use Docker
# docker_env:
#   image: my-docker-image:latest

# Entry points
entry_points:
  main:
    parameters:
      learning_rate: {type: float, default: 0.01}
      max_depth: {type: int, default: 5}
      data_path: {type: path, default: "data/train.csv"}
    command: "python train.py --lr {learning_rate} --depth {max_depth} --data {data_path}"
  
  evaluate:
    parameters:
      model_path: {type: path}
      test_data: {type: path}
    command: "python evaluate.py --model {model_path} --data {test_data}"
```

### Q4: What parameter types are supported?
**A:**
| Type | Description | Example Value | Use Case |
|------|-------------|---------------|----------|
| `string` | Text | `"hello"` | Model names, tags |
| `float` | Decimal | `0.01` | Learning rate, threshold |
| `int` | Integer | `100` | Epochs, batch size |
| `path` | File/folder path | `"data/train.csv"` | Data files, model paths |
| `uri` |Resource URI | `"s3://bucket/file"` | Remote data, models |

**Example:**
```yaml
parameters:
  model_name: {type: string, default: "RandomForest"}
  learning_rate: {type: float, default: 0.01}
  n_estimators: {type: int, default: 100}
  data_path: {type: path}
  model_uri: {type: uri}
```

### Q5: What's the difference between conda, virtualenv, and docker environments?
**A:**
| Environment | Pros | Cons | Best For |
|------------|------|------|----------|
| **Conda** | Cross-platform, handles non-Python deps | Slower, larger | Scientific Python |
| **Virtualenv** | Fast, lightweight | Python-only | Simple Python projects |
| **Docker** | Complete system isolation | Requires Docker | Production, complex deps |

**Conda example (`conda.yaml`):**
```yaml
name: ml_env
channels:
  - defaults
  - conda-forge
dependencies:
  - python=3.9
  - pip
  - pip:
      - mlflow
      - scikit-learn==1.0.2
      - pandas==1.3.0
```

**Virtualenv example (`python_env.yaml`):**
```yaml
python: 3.9.0
build_dependencies:
  - pip
  - setuptools
  - wheel
dependencies:
  - mlflow
  - scikit-learn==1.0.2
  - pandas==1.3.0
```

---

## Parameterization & Execution

### Q6: How do you run an MLflow Project locally?
**A:**
```bash
# Run with default parameters
mlflow run .

# Run with custom parameters
mlflow run . -P learning_rate=0.001 -P max_depth=10

# Run specific entry point
mlflow run . -e evaluate -P model_path=model.pkl

# Run from GitHub
mlflow run https://github.com/user/repo -P learning_rate=0.01

# Run specific version from GitHub
mlflow run https://github.com/user/repo -v main -P lr=0.01
```

### Q7: How do you run Projects programmatically?
**A:**
```python
import mlflow

# Run local project
run = mlflow.run(
    uri=".",  # Current directory
    parameters={
        "learning_rate": 0.01,
        "max_depth": 5,
        "data_path": "data/train.csv"
    },
    experiment_name="my_experiment"
)

# Get run info
print(f"Run ID: {run.run_id}")

# Run from GitHub
run = mlflow.run(
    uri="https://github.com/user/ml-project",
    version="v1.0.0",  # Git tag/branch/commit
    parameters={"epochs": 100}
)

# Wait for completion and get metrics
from mlflow.tracking import MlflowClient
client = MlflowClient()
run_data = client.get_run(run.run_id)
accuracy = run_data.data.metrics["accuracy"]
print(f"Accuracy: {accuracy}")
```

### Q8: How do you run Projects on remote infrastructure?
**A:**
**Databricks:**
```bash
mlflow run . \
  --backend databricks \
  --backend-config cluster-config.json \
  -P learning_rate=0.01
```

**Kubernetes:**
```bash
mlflow run . \
  --backend kubernetes \
  --backend-config k8s-config.json \
  -P learning_rate=0.01
```

**Benefits:**
  - Leverage cloud compute (GPUs, large memory)
- Scale to large datasets
- Run multiple experiments in parallel

### Q9: How do you pass file paths as parameters?
**A:**
```yaml
# MLproject
entry_points:
  main:
    parameters:
      train_data: {type: path}
      test_data: {type: path}
    command: "python train.py --train {train_data} --test {test_data}"
```

```bash
# Run with local files
mlflow run . \
  -P train_data=data/train.csv \
  -P test_data=data/test.csv

# Run with remote files (downloaded automatically)
mlflow run . \
  -P train_data=s3://bucket/train.csv \
  -P test_data=s3://bucket/test.csv
```

**MLflow automatically downloads remote files!**

---

## Multi-Step Workflows

### Q10: How do you create a multi-step ML pipeline?
**A:** Create multiple entry points and chain them:

**MLproject:**
```yaml
entry_points:
  # Step 1: Data preprocessing
  preprocess:
    parameters:
      raw_data: {type: path}
      output_path: {type: path}
    command: "python preprocess.py --input {raw_data} --output {output_path}"
  
  # Step 2: Feature engineering
  features:
    parameters:
      clean_data: {type: path}
      output_path: {type: path}
    command: "python feature_engineering.py --input {clean_data} --output {output_path}"
  
  # Step 3: Training
  train:
    parameters:
      features_path: {type: path}
      learning_rate: {type: float, default: 0.01}
    command: "python train.py --features {features_path} --lr {learning_rate}"
  
  # Step 4: Evaluation
  evaluate:
    parameters:
      model_uri: {type: uri}
      test_data: {type: path}
    command: "python evaluate.py --model {model_uri} --data {test_data}"
```

### Q11: How do you chain project steps together?
**A:** Use a main orchestration script:

**pipeline.py:**
```python
import mlflow
import os

def run_pipeline():
    # Step 1: Preprocess data
    preprocess_run = mlflow.run(
        ".",
        entry_point="preprocess",
        parameters={
            "raw_data": "data/raw.csv",
            "output_path": "data/clean.csv"
        }
    )
    
    # Step 2: Feature engineering
    features_run = mlflow.run(
        ".",
        entry_point="features",
        parameters={
            "clean_data": "data/clean.csv",
            "output_path": "data/features.csv"
        }
    )
    
    # Step 3: Train model
    train_run = mlflow.run(
        ".",
        entry_point="train",
        parameters={
            "features_path": "data/features.csv",
            "learning_rate": 0.01
        }
    )
    
    # Step 4: Evaluate
    # Get model URI from training run
    model_uri = f"runs:/{train_run.run_id}/model"
    
    evaluate_run = mlflow.run(
        ".",
        entry_point="evaluate",
        parameters={
            "model_uri": model_uri,
            "test_data": "data/test.csv"
        }
    )
    
    print(f"Pipeline complete!")
    print(f"Training run: {train_run.run_id}")
    print(f"Evaluation run: {evaluate_run.run_id}")

if __name__ == "__main__":
    run_pipeline()
```

### Q12: How do you ensure correct execution order?
**A:** Projects execute synchronously by default:

```python
# Sequential execution (each waits for previous)
run1 = mlflow.run(".", entry_point="step1", synchronous=True)
run2 = mlflow.run(".", entry_point="step2", synchronous=True)
run3 = mlflow.run(".", entry_point="step3", synchronous=True)

# Parallel execution (don't wait)
run1 = mlflow.run(".", entry_point="step1", synchronous=False)
run2 = mlflow.run(".", entry_point="step2", synchronous=False)

# Wait for all to complete
from mlflow.tracking import MlflowClient
client = MlflowClient()

for run_id in [run1.run_id, run2.run_id]:
    while client.get_run(run_id).info.status == "RUNNING":
        time.sleep(1)
```

### Q13: How do you pass outputs from one step to another?
**A:** Three methods:

**Method 1: Write to shared location**
```python
# Step 1: Save output
with mlflow.start_run():
    processed_data.to_csv("artifacts/processed.csv")
    mlflow.log_artifact("artifacts/processed.csv")

# Step 2: Load from artifact
mlflow.run(".", entry_point="train", parameters={
    "data_path": "artifacts/processed.csv"
})
```

**Method 2: Use run ID to reference artifacts**
```python
# Step 1
run1 = mlflow.run(".", entry_point="preprocess")

# Step 2: Reference previous run's artifacts
data_uri = f"runs:/{run1.run_id}/processed_data.csv"
run2 = mlflow.run(".", entry_point="train", parameters={
    "data_uri": data_uri
})
```

**Method 3: Use tags/variables**
```python
# Step 1: Tag output location
with mlflow.start_run() as run:
    output_path = "s3://bucket/data.csv"
    mlflow.set_tag("output_path", output_path)
    
# Step 2: Read tag
client = MlflowClient()
output_path = client.get_run(run1.run_id).data.tags["output_path"]
run2 = mlflow.run(".", parameters={"input_path": output_path})
```

---

## Environment Management

### Q14: When should you use Conda vs Docker environments?
**A:**
| Scenario | Use Conda | Use Docker |
|----------|-----------|------------|
| Simple Python project | ✅ | ❌ |
| Need system dependencies (e.g., Java, C++ libs) | ❌ | ✅ |
| GPU support needed | ❌ | ✅ |
| Deploy to Kubernetes | ❌ | ✅ |
| Local development | ✅ | ✅ |
| Maximum reproducibility | ❌ | ✅ |

### Q15: How do you create a Conda environment for a project?
**A:**
```yaml
# conda.yaml
name: my_ml_project
channels:
  - defaults
  - conda-forge
dependencies:
  - python=3.9
  - pip
  - numpy=1.21.0
  - pandas=1.3.0
  - pip:
      - mlflow==2.0.0
      - scikit-learn==1.0.2
      - xgboost==1.5.0
```

**Test locally:**
```bash
# Create environment
conda env create -f conda.yaml

# Activate
conda activate my_ml_project

# Run project
python train.py
```

### Q16: How do you create a Docker environment for a project?
**A:**
**Method 1: Specify Docker image in MLproject**
```yaml
# MLproject
name: MyProject

docker_env:
  image: python:3.9-slim
  # Or use custom image
  # image: myregistry/ml-base:v1.0

entry_points:
  main:
    command: "python train.py"
```

**Method 2: Custom Dockerfile**
```dockerfile
# Dockerfile
FROM python:3.9-slim

# Install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy code
COPY . /app
WORKDIR /app

# Default command
CMD ["python", "train.py"]
```

```yaml
# MLproject
name: MyProject
docker_env:
  image: ml-project:latest  # Build with: docker build -t ml-project:latest .
```

### Q17: How do you handle GPU dependencies in projects?
**A:**
**Using Docker (recommended for GPU):**
```yaml
# MLproject
docker_env:
  image: nvidia/cuda:11.8-cudnn8-runtime-ubuntu22.04

entry_points:
  train:
    command: "python train_gpu.py"
```

**requirements.txt:**
```
torch==2.0.0+cu118
torchvision==0.15.0+cu118
```

**Run with GPU:**
```bash
mlflow run . --docker-args="--gpus all"
```

---

## Common Patterns

### Q18: What's the complete pattern for a production-ready MLflow Project?
**A:**
```
my_project/
├── MLproject              # Project specification
├── conda.yaml            # Environment
├── requirements.txt      # Pip dependencies
├── README.md             # Documentation
├── src/
│   ├── preprocess.py     # Data preprocessing
│   ├── train.py          # Model training
│   ├── evaluate.py       # Evaluation
│   └── utils.py          # Shared utilities
├── tests/
│   └── test_pipeline.py  # Tests
└── config/
    └── default.yaml      # Default configuration
```

**MLproject:**
```yaml
name: ProductionMLPipeline

conda_env: conda.yaml

entry_points:
  # Full pipeline
  main:
    parameters:
      data_path: {type: path}
      config: {type: path, default: "config/default.yaml"}
    command: "python -m src.pipeline --data {data_path} --config {config}"
  
  # Individual steps
  preprocess:
    parameters:
      input_data: {type: path}
      output_path: {type: path}
    command: "python -m src.preprocess --input {input_data} --output {output_path}"
  
  train:
    parameters:
      train_data: {type: path}
      learning_rate: {type: float, default: 0.01}
      max_depth: {type: int, default: 5}
    command: "python -m src.train --data {train_data} --lr {learning_rate} --depth {max_depth}"
  
  evaluate:
    parameters:
      model_uri: {type: uri}
      test_data: {type: path}
    command: "python -m src.evaluate --model {model_uri} --data {test_data}"
```

**Run complete pipeline:**
```bash
mlflow run . -P data_path=data/input.csv
```

---

**You're now ready to move to Phase 5: Advanced MLOps! 🚀**
