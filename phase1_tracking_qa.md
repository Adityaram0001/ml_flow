# Phase 1: MLflow Tracking - Q&A Guide

## Core Tracking Concepts

### Q1: What is MLflow Tracking and why do we need it?
**A:** MLflow Tracking is a component that logs and tracks machine learning experiments. It solves the problem of "experiment chaos" where data scientists lose track of:
- Which hyperparameters produced the best results
- What version of the data was used
- Which model performed best on validation
- How to reproduce a specific result

Without tracking, teams often rely on scattered spreadsheets, notebooks with hardcoded values, or memory—all unreliable and non-reproducible.

### Q2: What is a "Run" in MLflow?
**A:** A Run is a single execution of your machine learning code. Each run represents one experiment trial and can log:
- **Parameters:** Input configurations (e.g., `learning_rate=0.01`, `n_estimators=100`)
- **Metrics:** Performance measurements (e.g., `accuracy=0.95`, `loss=0.23`)
- **Artifacts:** Output files (models, plots, CSVs)
- **Tags:** Metadata for organization (e.g., `team=data-science`, `priority=high`)

Think of a run as one row in your experiment spreadsheet.

### Q3: What is an "Experiment" in MLflow?
**A:** An Experiment is a logical grouping of related runs. For example:
- Experiment: "Customer Churn Prediction"
  - Run 1: Logistic Regression with default params
  - Run 2: Random Forest with 100 trees
  - Run 3: XGBoost with tuned hyperparameters

Experiments help organize runs by project, model type, or business objective.

### Q4: What is the Tracking URI and why is it important?
**A:** The Tracking URI tells MLflow where to store experiment data. It can be:
- **Local file:** `file:///path/to/mlruns` (default, good for solo work)
- **Local SQLite:** `sqlite:///mlflow.db` (lightweight database)
- **Remote database:** `postgresql://user:pass@host/db` (team collaboration)
- **Remote server:** `http://mlflow-server:5000` (centralized tracking)

**Why important?**
- Local URIs don't support collaboration
- Remote URIs enable teams to share experiments
- Database backends enable faster queries and better scaling

### Q5: How do you configure the Tracking URI?
**A:** Three ways:
```python
# Method 1: Environment variable (recommended for team settings)
export MLFLOW_TRACKING_URI=http://mlflow-server:5000

# Method 2: In code
import mlflow
mlflow.set_tracking_uri("postgresql://user:pass@host/db")

# Method 3: Default (if not set, uses ./mlruns folder)
# No configuration needed
```

---

## Logging Essentials

### Q6: What is `mlflow.set_experiment()` and when should you use it?
**A:** It creates or sets the active experiment for subsequent runs.
```python
mlflow.set_experiment("customer_churn_v2")
```

**When to use:**
- At the start of your script/notebook
- When switching between different projects
- To organize runs by project phase (e.g., "exploration", "production_candidates")

**Best practice:** Use descriptive names with versioning when needed.

### Q7: What is `mlflow.autolog()` and what are its benefits?
**A:** `autolog()` automatically logs parameters, metrics, and models for supported frameworks without manual code.

**Supported frameworks:**
- Scikit-Learn, XGBoost, LightGBM, CatBoost
- TensorFlow, Keras, PyTorch
- Spark MLlib, Statsmodels

**Example:**
```python
import mlflow
mlflow.autolog()

# Now training automatically logs everything!
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, max_depth=5)
model.fit(X_train, y_train)  # Params, metrics, model all logged!
```

**Benefits:**
- Zero boilerplate code
- Consistent logging across team
- Captures framework-specific metrics automatically

### Q8: When should you use manual logging instead of `autolog()`?
**A:** Use manual logging when:
1. **Custom metrics:** You have business-specific metrics (e.g., revenue impact, customer satisfaction)
2. **Custom preprocessing:** You want to log data transformation steps
3. **Complex workflows:** Multi-stage pipelines with intermediate results
4. **Fine control:** You need to exclude certain parameters or log conditionally

**Example:**
```python
with mlflow.start_run():
    mlflow.log_param("custom_threshold", 0.7)
    mlflow.log_metric("business_revenue", 50000.0)
    mlflow.log_metric("customer_retention", 0.85)
```

### Q9: What's the difference between parameters and metrics?
**A:**
| Aspect | Parameters | Metrics |
|--------|-----------|---------|
| **Type** | Inputs/configurations | Outputs/results |
| **Examples** | `learning_rate`, `batch_size`, `n_estimators` | `accuracy`, `loss`, `f1_score` |
| **Data Type** | String, int, float | Numeric only |
| **Changes** | Set once per run | Can log multiple times (e.g., per epoch) |
| **Purpose** | What you tuned | How well it performed |

### Q10: How do you log metrics that change over time (e.g., training loss per epoch)?
**A:** Use the `step` parameter:
```python
for epoch in range(100):
    loss = train_epoch(model)
    mlflow.log_metric("loss", loss, step=epoch)
    mlflow.log_metric("accuracy", acc, step=epoch)
```

This creates a time series you can visualize in the MLflow UI.

### Q11: What are artifacts and when should you log them?
**A:** Artifacts are files associated with a run:
- **Model files:** Serialized models (.pkl, .h5, .pt)
- **Visualizations:** Plots (confusion matrix, ROC curve)
- **Data samples:** Example predictions, feature importance CSVs
- **Configs:** YAML/JSON configuration files

**When to log:**
```python
import matplotlib.pyplot as plt

# Log a plot
plt.plot(history)
plt.savefig("training_history.png")
mlflow.log_artifact("training_history.png")

# Log a directory
mlflow.log_artifact("plots/")  # Logs entire folder

# Log a CSV
df.to_csv("predictions.csv")
mlflow.log_artifact("predictions.csv")
```

---

## Advanced Tracking

### Q12: What are nested runs and when should you use them?
**A:** Nested runs create parent-child relationships between runs.

**Use cases:**
1. **Hyperparameter optimization:** Parent = optimization study, Children = individual trials
2. **Cross-validation:** Parent = model, Children = each fold
3. **Ensemble models:** Parent = ensemble, Children = individual base models

**Example:**
```python
# Parent run: Hyperparameter search
with mlflow.start_run(run_name="RandomSearch_XGBoost") as parent:
    for i, params in enumerate(param_grid):
        # Child run: Individual trial
        with mlflow.start_run(run_name=f"trial_{i}", nested=True):
            mlflow.log_params(params)
            model = train_model(params)
            mlflow.log_metric("accuracy", evaluate(model))
```

### Q13: What are tags and how are they different from parameters?
**A:** Tags are metadata labels for organization and filtering.

**Parameters vs Tags:**
| Parameters | Tags |
|-----------|------|
| Model hyperparameters | Organizational metadata |
| `learning_rate=0.01` | `team=marketing`, `priority=high` |
| Used by the algorithm | Used by humans |
| Affect model training | Don't affect training |

**Example usage:**
```python
mlflow.set_tag("team", "data-science")
mlflow.set_tag("model_type", "classifier")
mlflow.set_tag("production_ready", "yes")
mlflow.set_tag("jira_ticket", "DS-1234")
```

**Benefits:** Filter runs in UI by business context, not just metrics.

### Q14: How do you log to remote artifact stores (S3, Azure Blob, GCS)?
**A:** Configure the tracking server with artifact root:

**S3 Example:**
```bash
# Start tracking server with S3 artifact storage
mlflow server \
  --backend-store-uri postgresql://user:pass@host/db \
  --default-artifact-root s3://my-bucket/mlflow-artifacts
```

**In code (client side):**
```python
# Just use MLflow normally - artifacts automatically go to S3
mlflow.set_tracking_uri("http://mlflow-server:5000")

with mlflow.start_run():
    mlflow.log_artifact("model.pkl")  # Automatically uploaded to S3
```

**Benefits:** Team collaboration, unlimited storage, cost-effective at scale.

### Q15: What system metrics should you track?
**A:** Beyond model metrics, track computational resources:

```python
import psutil
import GPUtil

with mlflow.start_run():
    # GPU metrics
    gpus = GPUtil.getGPUs()
    if gpus:
        mlflow.log_metric("gpu_memory_used", gpus[0].memoryUsed)
        mlflow.log_metric("gpu_utilization", gpus[0].load * 100)
    
    # CPU/Memory
    mlflow.log_metric("cpu_percent", psutil.cpu_percent())
    mlflow.log_metric("memory_percent", psutil.virtual_memory().percent)
    
    # Training time
    import time
    start = time.time()
    train_model()
    mlflow.log_metric("training_time_seconds", time.time() - start)
```

---

## Experiment Management Best Practices

### Q16: How do you search and filter runs programmatically?
**A:** Use `MlflowClient.search_runs()` with filter expressions:

```python
from mlflow import MlflowClient
client = MlflowClient()

# Find runs with accuracy > 0.9
runs = client.search_runs(
    experiment_ids=["1"],
    filter_string="metrics.accuracy > 0.9",
    order_by=["metrics.accuracy DESC"],
    max_results=10
)

# Complex filters
runs = client.search_runs(
    experiment_ids=["1"],
    filter_string="metrics.accuracy > 0.9 AND params.learning_rate < 0.01 AND tags.team = 'ml-ops'"
)

# Access run data
for run in runs:
    print(run.data.params)
    print(run.data.metrics)
```

**Filter syntax:**
- Comparisons: `>`, `<`, `>=`, `<=`, `=`, `!=`
- Logic: `AND`, `OR`
- Attributes: `metrics.`, `params.`, `tags.`, `attributes.`

### Q17: How do you compare runs programmatically?
**A:** Convert runs to pandas DataFrame for analysis:

```python
import mlflow
import pandas as pd

# Get all runs from an experiment
experiment_id = "1"
runs = mlflow.search_runs(experiment_ids=[experiment_id])

# Now it's a DataFrame!
print(runs[["metrics.accuracy", "params.learning_rate", "params.n_estimators"]])

# Find best run
best_run = runs.loc[runs["metrics.accuracy"].idxmax()]
print(f"Best accuracy: {best_run['metrics.accuracy']}")
print(f"Best params: LR={best_run['params.learning_rate']}")

# Statistical analysis
print(runs[["metrics.accuracy", "metrics.f1_score"]].describe())
```

### Q18: What's the proper way to use context managers with MLflow?
**A:** Always use `with mlflow.start_run()` for automatic cleanup:

**Good (with context manager):**
```python
with mlflow.start_run():
    mlflow.log_param("alpha", 0.5)
    model = train()
    mlflow.log_metric("accuracy", 0.9)
# Run automatically closed, even if exception occurs
```

**Bad (without context manager):**
```python
mlflow.start_run()  # ❌ Can leave runs open if error occurs
mlflow.log_param("alpha", 0.5)
model = train()  # If this crashes, run stays open!
mlflow.log_metric("accuracy", 0.9)
mlflow.end_run()  # May never execute
```

### Q19: How do you clean up old experiments to manage storage?
**A:** Use lifecycle management:

```python
from mlflow import MlflowClient
from datetime import datetime, timedelta

client = MlflowClient()

# Archive experiments older than 90 days
all_experiments = client.search_experiments()
cutoff_date = datetime.now() - timedelta(days=90)

for exp in all_experiments:
    if exp.lifecycle_stage == "active":
        # Check last modified time
        runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=1)
        if runs and runs[0].info.end_time:
            run_date = datetime.fromtimestamp(runs[0].info.end_time / 1000)
            if run_date < cutoff_date:
                # Delete old runs
                for run in client.search_runs(experiment_ids=[exp.experiment_id]):
                    client.delete_run(run.info.run_id)
```

### Q20: How do you handle parallel runs safely?
**A:** Each run is independent with unique run_id:

```python
from concurrent.futures import ThreadPoolExecutor
import mlflow

def train_model(params):
    # Each thread gets its own run
    with mlflow.start_run(run_name=f"trial_{params['trial_id']}"):
        mlflow.log_params(params)
        model = train(params)
        accuracy = evaluate(model)
        mlflow.log_metric("accuracy", accuracy)
        return accuracy

# Run 10 experiments in parallel
param_grid = [{"trial_id": i, "learning_rate": lr} 
              for i, lr in enumerate([0.001, 0.01, 0.1, ...])]

with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(train_model, param_grid))
```

---

## Logging Best Practices

### Q21: What should you NOT log to avoid artifact bloat?
**A:** Avoid logging:
- ❌ **Raw datasets** (log data version/hash instead)
- ❌ **Debug logs** (use proper logging frameworks)
- ❌ **Temporary files** (clean up before logging)
- ❌ **Redundant artifacts** (don't log same plot 100 times)
- ❌ **Large intermediate results** (log summaries instead)

**Instead:**
- ✅ Log data hash/version: `mlflow.log_param("data_sha256", hash)`
- ✅ Log data location: `mlflow.log_param("data_path", "s3://bucket/data.csv")`
- ✅ Log data statistics: `mlflow.log_dict(df.describe().to_dict(), "data_stats.json")`

### Q22: How do you use structured logging for complex metrics?
**A:** Use `log_dict()` or `log_metrics()` for batch logging:

```python
# Log dictionary of metrics at once
metrics = {
    "train_accuracy": 0.95,
    "val_accuracy": 0.92,
    "test_accuracy": 0.91,
    "f1_score": 0.93,
    "precision": 0.94,
    "recall": 0.92
}
mlflow.log_metrics(metrics)

# Log JSON/YAML configuration
config = {
    "model": {"type": "RandomForest", "params": {...}},
    "data": {"source": "s3://...", "version": "v2"}
}
mlflow.log_dict(config, "config.json")
```

### Q23: How do you optimize artifact logging for large files?
**A:** Use compression and selective logging:

```python
import gzip
import pickle

# Compress artifacts before logging
with gzip.open("model_compressed.pkl.gz", "wb") as f:
    pickle.dump(model, f)
mlflow.log_artifact("model_compressed.pkl.gz")

# Log only essential artifacts
if epoch % 10 == 0:  # Log every 10 epochs, not every epoch
    mlflow.log_metric("checkpoint_accuracy", acc, step=epoch)
    mlflow.log_artifact(f"checkpoint_{epoch}.pt")
```

---

## Common Patterns

### Q24: What's the complete pattern for a typical training run?
**A:**
```python
import mlflow

# 1. Set experiment
mlflow.set_experiment("customer_churn")

# 2. Start run with context manager
with mlflow.start_run(run_name="xgboost_v1"):
    # 3. Log params
    params = {"learning_rate": 0.1, "max_depth": 5, "n_estimators": 100}
    mlflow.log_params(params)
    
    # 4. Set tags
    mlflow.set_tag("model_type", "classifier")
    mlflow.set_tag("team", "data-science")
    
    # 5. Train model
    model = train_model(params)
    
    # 6. Evaluate and log metrics
    metrics = evaluate_model(model, X_test, y_test)
    mlflow.log_metrics(metrics)
    
    # 7. Log artifacts
    plot_confusion_matrix(y_test, y_pred)
    mlflow.log_artifact("confusion_matrix.png")
    
    # 8. Log model (covered in Phase 2)
    mlflow.sklearn.log_model(model, "model")
```

### Q25: How do you track data versions alongside model training?
**A:**
```python
import hashlib

def get_data_hash(df):
    return hashlib.sha256(df.to_csv().encode()).hexdigest()

with mlflow.start_run():
    # Log data versioning info
    data_hash = get_data_hash(train_df)
    mlflow.log_param("data_hash", data_hash)
    mlflow.log_param("data_source", "s3://bucket/data_v2.csv")
    mlflow.log_param("data_timestamp", datetime.now().isoformat())
    mlflow.log_param("n_samples", len(train_df))
    
    # Log data statistics as artifact
    stats = train_df.describe()
    stats.to_csv("data_statistics.csv")
    mlflow.log_artifact("data_statistics.csv")
    
    # Train model
    model = train_model(train_df)
```

---

**You're now ready to move to Phase 2: MLflow Models! 🚀**
