# Phases 5-9: Combined Advanced Topics - Q&A Guide

This guide combines advanced MLflow topics (Advanced MLOps, Data Management, Architecture, Security/Performance, and Framework Integrations) for streamlined learning.

---

## Phase 5: Advanced MLOps & 2026 Trends

### LLMOps

#### Q1: What is MLflow Tracing and why is it important for LLMs?
**A:** MLflow Tracing visualizes the execution flow of LLM applications, especially multi-step workflows like RAG (Retrieval-Augmented Generation) and agent systems.

**Why important for LLMs:**
- 🔍 Debug complex chains (retrieve → rerank → generate)
- ⏱️ Identify performance bottlenecks
- 💰 Track token usage and costs
- 🐛 Find where errors occur in pipelines

**Example:**
```python
import mlflow

# Enable tracing
mlflow.tracing.enable()

# Your LLM application
with mlflow.start_span(name="rag_pipeline") as span:
    # Step 1: Retrieval
    with mlflow.start_span(name="retrieve_documents"):
        docs = retrieve_from_vector_db(query)
        mlflow.log_inputs({"query": query})
        mlflow.log_outputs({"num_docs": len(docs)})
    
    # Step 2: Reranking
    with mlflow.start_span(name="rerank"):
        ranked_docs = rerank(docs, query)
    
    # Step 3: Generation
    with mlflow.start_span(name="generate_response"):
        response = llm.generate(ranked_docs, query)
        mlflow.log_outputs({"response": response, "tokens": 150})

# View trace in MLflow UI
```

#### Q2: How do you evaluate LLM outputs with mlflow.evaluate()?
**A:** Use LLM-as-a-judge for non-deterministic outputs:

```python
import mlflow

# Your LLM predictions
data = pd.DataFrame({
    "question": ["What is MLflow?", "How to deploy models?"],
    "answer": ["MLflow is an open-source platform...", "Deploy using..."],
    "ground_truth": ["MLflow is a platform for ML lifecycle", "Use mlflow models serve"]
})

# Evaluate using LLM as judge
results = mlflow.evaluate(
    data=data,
    model_type="question-answering",
    evaluators="default",
    extra_metrics=[
        mlflow.metrics.genai.answer_relevance(),  # Is answer relevant?
        mlflow.metrics.genai.faithfulness(),       # Is it factual?
        mlflow.metrics.genai.answer_correctness()  # Is it correct?
    ]
)

print(results.metrics)
# Output: {'answer_relevance': 0.92, 'faithfulness': 0.88, ...}
```

#### Q3: How do you track prompt engineering experiments?
**A:**
```python
import mlflow

prompts = {
    "v1": "Answer the question: {question}",
    "v2": "You are a helpful assistant. Question: {question}",
    "v3": "Context: {context}\nQuestion: {question}\nAnswer:"
}

for version, template in prompts.items():
    with mlflow.start_run(run_name=f"prompt_{version}"):
        # Log prompt as parameter
        mlflow.log_param("prompt_template", template)
        mlflow.log_param("prompt_version", version)
        
        # Test prompt
        responses = [llm.generate(template.format(question=q)) for q in test_questions]
        
        # Evaluate
        accuracy = evaluate_responses(responses)
        mlflow.log_metric("accuracy", accuracy)
        
        # Log example outputs
        mlflow.log_dict({"examples": responses[:5]}, "sample_outputs.json")
```

### Production Infrastructure

#### Q4: How do you set up RBAC (Role-Based Access Control)?
**A:** Configure MLflow server with authentication:

**Step 1: Enable authentication**
```bash
mlflow server \
  --backend-store-uri postgresql://user:pass@host/mlflow \
  --default-artifact-root s3://bucket/artifacts \
  --app-name basic-auth \
  --auth-config-path auth_config.yaml
```

**Step 2: Define roles in auth_config.yaml**
```yaml
# auth_config.yaml
users:
  - username: data_scientist
    password: hashed_password
    role: data_scientist
  
  - username: ml_engineer  
    password: hashed_password
    role: ml_engineer
  
  - username: viewer
    password: hashed_password
    role: viewer

roles:
  data_scientist:
    permissions:
      - CREATE_EXPERIMENT
      - LOG_RUN
      - READ_RUN
      - CREATE_REGISTERED_MODEL
      - UPDATE_REGISTERED_MODEL
  
  ml_engineer:
    permissions:
      - ALL  # Full access
  
  viewer:
    permissions:
      - READ_RUN
      - READ_REGISTERED_MODEL

 experiments:
  customer_churn:  # Experiment-level permissions
    allowed_roles:
      - data_scientist
      - ml_engineer
```

### CI/CD Integration

#### Q5: How do you automate model testing with GitHub Actions?
**A:**
```yaml
# .github/workflows/ml-pipeline.yml
name: ML Pipeline

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  train-and-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.9
      
      - name: Install dependencies
        run: |
          pip install mlflow scikit-learn pytest
      
      - name: Train model
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
        run: |
          python train.py
      
      - name: Run tests
        run: |
          pytest tests/test_model.py
      
      - name: Register model if tests pass
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
        run: |
          python register_model.py
```

#### Q6: How do you automate model promotion based on metrics?
**A:**
```python
# promote_model.py
from mlflow import MlflowClient

client = MlflowClient()

# Get Staging model
staging_versions = client.get_latest_versions("MyModel", stages=["Staging"])
if not staging_versions:
    print("No staging model found")
    exit(0)

staging_version = staging_versions[0]

# Get metrics from run
run = client.get_run(staging_version.run_id)
accuracy = run.data.metrics.get("accuracy", 0)
f1_score = run.data.metrics.get("f1_score", 0)

# Promotion criteria
ACCURACY_THRESHOLD = 0.90
F1_THRESHOLD = 0.88

if accuracy >= ACCURACY_THRESHOLD and f1_score >= F1_THRESHOLD:
    # Promote to Production
    client.transition_model_version_stage(
        name="MyModel",
        version=staging_version.version,
        stage="Production",
        archive_existing_versions=True
    )
    print(f"✅ Promoted version {staging_version.version} to Production")
else:
    print(f"❌ Model didn't meet criteria (acc={accuracy}, f1={f1_score})")
```

### Drift & Monitoring

#### Q7: How do you detect model drift?
**A:**
```python
import mlflow
from scipy.stats import ks_2samp
import pandas as pd

def detect_data_drift(training_data, production_data, threshold=0.05):
    """Kolmogorov-Smirnov test for distribution drift"""
    drift_results = {}
    
    for column in training_data.columns:
        statistic, p_value = ks_2samp(
            training_data[column],
            production_data[column]
        )
        
        drift_results[column] = {
            'statistic': statistic,
            'p_value': p_value,
            'drift_detected': p_value < threshold
        }
    
    return drift_results

# Log drift detection
with mlflow.start_run(run_name="drift_monitoring"):
    drift = detect_data_drift(train_df, prod_df)
    
    # Log drift metrics
    for col, results in drift.items():
        mlflow.log_metric(f"drift_{col}_pvalue", results['p_value'])
        mlflow.log_metric(f"drift_{col}_detected", int(results['drift_detected']))
    
    # Alert if drift detected
    if any(r['drift_detected'] for r in drift.values()):
        mlflow.set_tag("alert", "DRIFT_DETECTED")
        print("⚠️ Data drift detected! Consider retraining.")
```

---

## Phase 6: Data Management & Versioning

#### Q8: How do you log datasets with mlflow.log_input()? (MLflow 2.3+)
**A:**
```python
import mlflow
from mlflow.data.pandas_dataset import PandasDataset

with mlflow.start_run():
    # Create dataset object
    dataset = PandasDataset(
        df=train_df,
        source="s3://bucket/train_data_v2.csv",
        name="customer_data",
        digest="abc123..."  # Hash of data
    )
    
    # Log dataset
    mlflow.log_input(dataset, context="training")
    
    # Train model
    model = train_model(train_df)
    mlflow.sklearn.log_model(model, "model")

# Later: Retrieve dataset info
run = mlflow.get_run(run_id)
dataset_info = run.inputs.dataset_inputs[0]
print(f"Dataset: {dataset_info.dataset.name}")
print(f"Source: {dataset_info.dataset.source}")
print(f"Digest: {dataset_info.dataset.digest}")
```

#### Q9: How do you integrate with Feature Stores (Feast)?
**A:**
```python
from feast import FeatureStore
import mlflow

# Initialize Feast
store = FeatureStore(repo_path=".")

# Get features
entity_df = pd.DataFrame({"customer_id": [1, 2, 3]})
features = store.get_historical_features(
    entity_df=entity_df,
    features=["customer_features:age", "customer_features:balance"]
).to_df()

with mlflow.start_run():
    # Log feature store info
    mlflow.log_param("feature_store", "feast")
    mlflow.log_param("features_used", ["age", "balance"])
    mlflow.log_param("feature_version", "v1.2")
    
    # Train with features
    model = train_model(features)
    mlflow.sklearn.log_model(model, "model")
```

---

## Phase 7: MLflow Architecture & Configuration

#### Q10: What's the difference between Backend Store and Artifact Store?
**A:**
| Aspect | Backend Store | Artifact Store |
|--------|--------------|---------------|
| **Stores** | Params, metrics, tags (metadata) | Models, plots, large files |
| **Size** | Small (KB-MB) | Large (MB-GB) |
| **Type** | Database | Object storage |
| **Examples** | PostgreSQL, MySQL, SQLite | S3, Azure Blob, GCS, HDFS |
| **Access** | SQL queries | File downloads |

**Configuration:**
```bash
mlflow server \
  --backend-store-uri postgresql://user:pass@host/mlflow \
  --default-artifact-root s3://my-bucket/mlflow-artifacts
```

#### Q11: What are the two MLflow server modes?
**A:**
**Mode 1: Backend-only (Metadata proxy)**
- Server handles metadata storage
- Clients upload artifacts directly to storage (S3, etc.)
- Faster for large files

```bash
mlflow server \
  --backend-store-uri postgresql://... \
  --default-artifact-root s3://bucket/
```

**Mode 2: Artifact proxy**
- Server handles both metadata AND artifacts
- Clients upload through server
- Better for security (centralized access control)

```bash
mlflow server \
  --backend-store-uri postgresql://... \
  --default-artifact-root s3://bucket/ \
  --serve-artifacts  # Enable artifact proxy
```

---

## Phase 8: Security, Performance & Scalability

#### Q12: How do you optimize database performance for large-scale tracking?
**A:**
**Add indexes for common queries:**
```sql
-- Index on experiment_id for faster run lookups
CREATE INDEX idx_runs_experiment ON runs(experiment_id);

-- Index on metrics for filtering
CREATE INDEX idx_metrics_key_value ON metrics(key, value);

-- Index on tags for filtering
CREATE INDEX idx_tags_key_value ON tags(key, value);

-- Composite index for common queries
CREATE INDEX idx_runs_exp_start ON runs(experiment_id, start_time DESC);
```

**Connection pooling:**
```python
# Configure in tracking URI
tracking_uri = "postgresql://user:pass@host/mlflow?pool_size=20&max_overflow=10"
mlflow.set_tracking_uri(tracking_uri)
```

#### Q13: How do you implement high-availability for MLflow?
**A:**
```
┌─────────────────┐
│  Load Balancer  │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼──┐  ┌──▼───┐
│MLflow│  │MLflow│  (Multiple tracking servers)
│Server│  │Server│
└───┬──┘  └──┬───┘
    │        │
    └────┬───┘
         │
┌────────▼────────┐
│   PostgreSQL    │  (Database with replication)
│  (Primary+Replica)│
└─────────────────┘
         │
┌────────▼────────┐
│   S3 Bucket     │  (Artifact storage)
└─────────────────┘
```

**Load balancer configuration (nginx):**
```nginx
upstream mlflow_servers {
    server mlflow1:5000;
    server mlflow2:5000;
    server mlflow3:5000;
}

server {
    listen 80;
    location / {
        proxy_pass http://mlflow_servers;
        proxy_set_header Host $host;
    }
}
```

---

## Phase 9: Framework Integrations & Practical Examples

#### Q14: How do you track PyTorch training with automatic logging?
**A:**
```python
import mlflow
import torch
import torch.nn as nn

# Enable autologging
mlflow.pytorch.autolog()

with mlflow.start_run():
    # Define model
    model = nn.Sequential(
        nn.Linear(10, 50),
        nn.ReLU(),
        nn.Linear(50, 1)
    )
    
    # Train (automatically logged!)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    for epoch in range(100):
        optimizer.zero_grad()
        output = model(X_train)
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()
    
    # Model, parameters, and metrics automatically logged!
```

#### Q15: How do you integrate with Optuna for hyperparameter tuning?
**A:**
```python
import optuna
import mlflow
from mlflow.tracking import MlflowClient

def objective(trial):
    # Suggest hyperparameters
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
    max_depth = trial.suggest_int("max_depth", 3, 10)
    n_estimators = trial.suggest_int("n_estimators", 50, 300)
    
    # Log as child run
    with mlflow.start_run(nested=True):
        # Train model
        model = RandomForestClassifier(
            max_depth=max_depth,
            n_estimators=n_estimators
        )
        model.fit(X_train, y_train)
        
        # Evaluate
        accuracy = model.score(X_test, y_test)
        
        # Log to MLflow
        mlflow.log_params(trial.params)
        mlflow.log_metric("accuracy", accuracy)
        
        return accuracy

# Run optimization
with mlflow.start_run(run_name="optuna_study"):
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)
    
    # Log best parameters
    mlflow.log_params(study.best_params)
    mlflow.log_metric("best_accuracy", study.best_value)
```

#### Q16: How do you track Hugging Face transformer fine-tuning?
**A:**
```python
import mlflow
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

# Enable autologging
mlflow.transformers.autolog()

with mlflow.start_run():
    # Load model
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        logging_steps=10,
        evaluation_strategy="epoch"
    )
    
    # Train (automatically logged!)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset
    )
    
    trainer.train()
    
    # Model, tokenizer, metrics all logged automatically!
```

#### Q17: How do you track Spark MLlib jobs?
**A:**
```python
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import mlflow

with mlflow.start_run():
    # Train Spark model
    rf = RandomForestClassifier(
        numTrees=100,
        maxDepth=5,
        labelCol="label",
        featuresCol="features"
    )
    
    model = rf.fit(train_df)
    
    # Evaluate
    predictions = model.transform(test_df)
    evaluator = BinaryClassificationEvaluator()
    auc = evaluator.evaluate(predictions)
    
    # Log to MLflow
    mlflow.log_param("numTrees", 100)
    mlflow.log_param("maxDepth", 5)
    mlflow.log_metric("auc", auc)
    
    # Log model
    mlflow.spark.log_model(model, "spark_model")
```

#### Q18: What are common mistakes to avoid?
**A:**
| Mistake | Problem | Solution |
|---------|---------|----------|
| Logging raw datasets | Artifact bloat | Log data hash/version |
| Not using signatures | Production schema errors | Always infer signatures |
| Hardcoded versions | Can't update easily | Use aliases (@champion) |
| No model documentation | Team confusion | Add descriptions, tags |
| Ignoring monitoring | Silent failures | Track drift, performance |
| Single tracking server | No reliability | Use load balancing |
| No access control | Security risk | Enable RBAC |
| Logging every epoch | Too much data | Log every N epochs |

---

## Quick Reference: Complete MLflow Workflow

```python
import mlflow
from mlflow.models import infer_signature

# 1. Setup
mlflow.set_tracking_uri("http://mlflow-server:5000")
mlflow.set_experiment("production_model")

# 2. Train & Track
with mlflow.start_run(run_name="xgb_v1"):
    # Log everything
    params = {"learning_rate": 0.01, "max_depth": 5}
    mlflow.log_params(params)
    mlflow.set_tags({"team": "ml-ops", "priority": "high"})
    
    # Train
    model = train_model(params)
    
    # Evaluate
    metrics = {"accuracy": 0.95, "f1": 0.94}
    mlflow.log_metrics(metrics)
    
    # Log model with signature
    signature = infer_signature(X_train, model.predict(X_train))
    mlflow.sklearn.log_model(
        model,
        "model",
        signature=signature,
        registered_model_name="ProdModel"
    )

# 3. Promote model
from mlflow import MlflowClient
client = MlflowClient()

# Get version
versions = client.search_model_versions("name='ProdModel'")
version = versions[0].version

# Staging → Production
client.transition_model_version_stage("ProdModel", version, "Production")

# 4. Deploy
mlflow.sagemaker.deploy(
    app_name="prod-model",
    model_uri="models:/ProdModel/Production",
    region_name="us-west-2"
)

# 5. Monitor
# Track predictions, detect drift, update as needed
```

---

**You've mastered all MLflow concepts! Ready for hands-on projects! 🎉**
