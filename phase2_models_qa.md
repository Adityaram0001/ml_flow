# Phase 2: MLflow Models - Q&A Guide

## Model Flavors

### Q1: What is a model "flavor" in MLflow?
**A:** A flavor is a way MLflow understands how to save and load models from different ML frameworks. Each flavor knows:
- How to serialize the model to disk
- How to load the model back into memory
- What dependencies are required
- How to make predictions

Think of flavors as "translators" between MLflow and different ML libraries.

### Q2: What are the common built-in flavors in MLflow?
**A:** MLflow supports 20+ flavors:

**Traditional ML:**
- `mlflow.sklearn` - Scikit-learn models
- `mlflow.xgboost` - XGBoost models
- `mlflow.lightgbm` - LightGBM models
- `mlflow.catboost` - CatBoost models

**Deep Learning:**
- `mlflow.tensorflow` - TensorFlow/Keras models
- `mlflow.pytorch` - PyTorch models
- `mlflow.keras` - Keras-specific

**Others:**
- `mlflow.spark` - Spark MLlib models
- `mlflow.statsmodels` - Statistical models
- `mlflow.prophet` - Time series forecasting

### Q3: What is the `pyfunc` flavor and why is it special?
**A:** `pyfunc` (Python Function) is the **universal** flavor that wraps any model as a Python function with a `predict()` method.

**Why special:**
- Works with ANY library, even custom code
- Provides a consistent interface across all models
- Required for many deployment targets
- Allows custom pre/post-processing logic

**Every model logged in MLflow includes the pyfunc flavor automatically.**

### Q4: How do you log a scikit-learn model?
**A:**
```python
from sklearn.ensemble import RandomForestClassifier
import mlflow.sklearn

with mlflow.start_run():
    # Train model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    
    # Log model (method 1: specific flavor)
    mlflow.sklearn.log_model(model, "model")
    
    # Load it back
    loaded_model = mlflow.sklearn.load_model("runs:/<run_id>/model")
```

### Q5: What happens when you log a model in a specific flavor?
**A:** MLflow creates a directory with:
```
model/
├── MLmodel              # Metadata file (flavors, signature, dependencies)
├── conda.yaml          # Conda environment specification
├── python_env.yaml     # Python version and dependencies
├── requirements.txt    # Pip dependencies
├── model.pkl           # Serialized model (format varies by flavor)
└── input_example.json  # Optional: example input data
```

This makes the model **fully reproducible** - anyone can recreate the exact environment needed to run it.

### Q6: When would you create a custom model flavor?
**A:** Create a custom flavor when:
1. Using an unsupported ML library
2. Need framework-specific optimizations
3. Building a company-wide standard
4. Contributing to open source MLflow

**For most cases, use `pyfunc` instead** - it's simpler and works for 95% of use cases.

---

## Model Signatures & Schemas

### Q7: What is a Model Signature and why do you need it?
**A:** A signature defines the expected input and output schema (data types, shapes) for a model.

**Why needed:**
- **Prevents schema errors in production** (e.g., getting floats when expecting ints)
- **Documents the model interface** for other developers
- **Enables automatic validation** when serving models
- **Helps catch bugs early** before deployment

**Without signatures:** Your model might crash in production with cryptic errors.

### Q8: How do you create a Model Signature?
**A:** Three methods:

**Method 1: Infer from data (recommended)**
```python
from mlflow.models import infer_signature

# After training
predictions = model.predict(X_train)
signature = infer_signature(X_train, predictions)

mlflow.sklearn.log_model(model, "model", signature=signature)
```

**Method 2: Manual specification**
```python
from mlflow.types import Schema, ColSpec
from mlflow.models import ModelSignature

input_schema = Schema([
    ColSpec("double", "age"),
    ColSpec("double", "balance"),
    ColSpec("string", "job")
])
output_schema = Schema([ColSpec("long")])

signature = ModelSignature(inputs=input_schema, outputs=output_schema)
```

**Method 3: From pandas DataFrame**
```python
from mlflow.types import DataType
from mlflow.types.schema import Schema, ColSpec

signature = infer_signature(train_df, predictions_series)
```

### Q9: What types of data can signatures handle?
**A:** MLflow supports multiple data types:

**Tensor-based (arrays):**
```python
# For numpy arrays, PyTorch tensors, etc.
signature = infer_signature(
    np.array([[1, 2, 3]]),  # Shape: (1, 3)
    np.array([0])            # Shape: (1,)
)
```

**Column-based (DataFrames):**
```python
# For pandas DataFrames
signature = infer_signature(
    pd.DataFrame({"age": [25], "balance": [5000]}),
    pd.Series([1])
)
```

**Scalar values:**
```python
# Single values
signature = infer_signature(5, 10)
```

### Q10: What is an input example and should you always log it?
**A:** An input example is sample data showing how to call the model.

```python
input_example = X_train.iloc[:5]  # First 5 rows

mlflow.sklearn.log_model(
    model,
    "model",
    signature=signature,
    input_example=input_example  # Stored as JSON
)
```

**Should you log it?**
- ✅ **Yes** for complex models (helps users understand format)
- ✅ **Yes** for documentation purposes
- ❌ **No** if input data is sensitive or very large
- ❌ **No** if format is obvious (simple numeric arrays)

---

## Custom Python Models

### Q11: When should you use a custom pyfunc model?
**A:** Use custom pyfunc when you need:
1. **Custom preprocessing:** Scaling, encoding, feature engineering
2. **Custom postprocessing:** Threshold tuning, business logic
3. **Multi-model workflows:** Ensemble of different model types
4. **External resources:** Database lookups, API calls
5. **Unsupported frameworks:** Proprietary algorithms

**Example use case:** A fraud detection model that:
- Loads a scaler from disk
- Applies feature engineering
- Runs two models (random forest + XGBoost)
- Combines predictions with business rules

### Q12: How do you create a custom pyfunc model?
**A:**
```python
import mlflow.pyfunc
import pickle

class CustomModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        """Load model artifacts (called once when model loads)"""
        # Access artifacts saved with the model
        with open(context.artifacts["scaler"], "rb") as f:
            self.scaler = pickle.load(f)
        with open(context.artifacts["model"], "rb") as f:
            self.model = pickle.load(f)
    
    def predict(self, context, model_input):
        """Make predictions (called every inference)"""
        # Custom preprocessing
        scaled_input = self.scaler.transform(model_input)
        
        # Predict
        predictions = self.model.predict(scaled_input)
        
        # Custom postprocessing
        # E.g., apply business rule: flag if probability > 0.7
        flagged = predictions > 0.7
        
        return {"prediction": predictions, "flagged": flagged}

# Save the model
artifacts = {
    "scaler": "scaler.pkl",
    "model": "model.pkl"
}

mlflow.pyfunc.log_model(
    artifact_path="custom_model",
    python_model=CustomModel(),
    artifacts=artifacts
)
```

### Q13: What's the difference between `load_context()` and `predict()`?
**A:**
| Method | When Called | Purpose | Example Use |
|--------|------------|---------|-------------|
| `load_context()` | Once at model load time | Load heavy resources | Load model weights, scaler, lookup tables |
| `predict()` | Every inference request | Make predictions | Transform input, run model, postprocess |

**Tip:** Put expensive operations in `load_context()` to avoid repeating them for every prediction.

### Q14: How do you handle model dependencies in custom pyfunc?
**A:**
```python
# Specify conda environment
conda_env = {
    "channels": ["defaults", "conda-forge"],
    "dependencies": [
        "python=3.9",
        "pip",
        {
            "pip": [
                "mlflow",
                "scikit-learn==1.0.2",
                "xgboost==1.5.0",
                "pandas==1.3.0",
                "custom-internal-lib==2.0"  # Your company's library
            ]
        }
    ]
}

mlflow.pyfunc.log_model(
    artifact_path="model",
    python_model=CustomModel(),
    conda_env=conda_env  # Ensures reproducibility
)
```

---

## Multi-Model Workflows

### Q15: How do you create an ensemble model in MLflow?
**A:**
```python
class EnsembleModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # Load multiple models
        self.rf_model = mlflow.sklearn.load_model(context.artifacts["rf"])
        self.xgb_model = mlflow.xgboost.load_model(context.artifacts["xgb"])
        self.lr_model = mlflow.sklearn.load_model(context.artifacts["lr"])
    
    def predict(self, context, model_input):
        # Get predictions from all models
        rf_pred = self.rf_model.predict_proba(model_input)[:, 1]
        xgb_pred = self.xgb_model.predict_proba(model_input)[:, 1]
        lr_pred = self.lr_model.predict_proba(model_input)[:, 1]
        
        # Weighted average ensemble
        return 0.5 * rf_pred + 0.3 * xgb_pred + 0.2 * lr_pred

# Log ensemble
artifacts = {
    "rf": "runs:/<rf_run_id>/model",
    "xgb": "runs:/<xgb_run_id>/model",
    "lr": "runs:/<lr_run_id>/model"
}

mlflow.pyfunc.log_model(
    artifact_path="ensemble",
    python_model=EnsembleModel(),
    artifacts=artifacts
)
```

### Q16: How do you create a model pipeline with dependencies?
**A:** Example: Model B needs output from Model A

```python
class PipelineModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # Load preprocessing model (e.g., feature extractor)
        self.preprocessor = mlflow.pyfunc.load_model(
            context.artifacts["preprocessor"]
        )
        # Load main prediction model
        self.predictor = mlflow.sklearn.load_model(
            context.artifacts["predictor"]
        )
    
    def predict(self, context, model_input):
        # Step 1: Preprocess with Model A
        features = self.preprocessor.predict(model_input)
        
        # Step 2: Predict with Model B
        predictions = self.predictor.predict(features)
        
        return predictions
```

---

## Model Evaluation

### Q17: What is `mlflow.evaluate()` and when should you use it?
**A:** `mlflow.evaluate()` automatically computes metrics and generates visualizations for model evaluation.

**When to use:**
- Comparing multiple models systematically
- Generating evaluation reports
- Creating standard visualizations (confusion matrix, ROC curves)
- Benchmarking against baseline

**Example:**
```python
import mlflow

# Evaluate a sklearn model
eval_data = X_test
eval_labels = y_test

result = mlflow.evaluate(
    model="runs:/<run_id>/model",  # Model to evaluate
    data=X_test,                    # Test data
    targets=y_test,                 # True labels
    model_type="classifier",        # Type of model
    evaluators="default"            # Use default metrics
)

print(result.metrics)  # {'accuracy': 0.95, 'f1_score': 0.94, ...}
print(result.artifacts)  # Paths to confusion_matrix.png, roc_curve.png, etc.
```

### Q18: What metrics does `mlflow.evaluate()` compute for classifiers?
**A:** Automatic metrics for binary/multiclass classification:

**Binary Classification:**
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC, PR-AUC
- Log Loss

**Visualizations:**
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

**Example:**
```python
result = mlflow.evaluate(
    model=model_uri,
    data=X_test,
    targets=y_test,
    model_type="classifier"
)

# Access metrics
print(result.metrics["accuracy_score"])
print(result.metrics["roc_auc_score"])

# Artifacts saved automatically to run
# - confusion_matrix.png
# - roc_curve.png
# - precision_recall_curve.png
```

### Q19: What metrics does `mlflow.evaluate()` compute for regressors?
**A:** Automatic metrics for regression:

**Metrics:**
- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² (R-squared)
- Max Error

**Visualizations:**
- Residual plot (predicted vs actual)

```python
result = mlflow.evaluate(
    model=model_uri,
    data=X_test,
    targets=y_test,
    model_type="regressor"
)

print(result.metrics["mean_absolute_error"])
print(result.metrics["r2_score"])
```

### Q20: How do you create custom evaluators?
**A:**
```python
from mlflow.models import make_metric

def business_revenue_metric(eval_df, builtin_metrics):
    """Custom metric: revenue impact of predictions"""
    # eval_df has columns: prediction, target
    
    # Business logic: each correct prediction = $100 revenue
    correct = (eval_df["prediction"] == eval_df["target"]).sum()
    revenue = correct * 100
    return revenue

# Create metric function
revenue_metric = make_metric(
    eval_fn=business_revenue_metric,
    greater_is_better=True,
    name="estimated_revenue"
)

# Use in evaluation
result = mlflow.evaluate(
    model=model_uri,
    data=X_test,
    targets=y_test,
    model_type="classifier",
    extra_metrics=[revenue_metric]  # Add custom metric
)

print(result.metrics["estimated_revenue"])  # Your custom metric!
```

### Q21: How do you log and version evaluation datasets?
**A:**
```python
import mlflow

with mlflow.start_run():
    # Log training
    model = train_model(X_train, y_train)
    mlflow.sklearn.log_model(model, "model")
    
    # Save evaluation dataset as artifact
    eval_df = pd.DataFrame(X_test)
    eval_df['target'] = y_test
    eval_df.to_csv("eval_dataset.csv", index=False)
    mlflow.log_artifact("eval_dataset.csv", artifact_path="datasets")
    
    # Log evaluation results
    result = mlflow.evaluate(
        model="runs:/{}/model".format(mlflow.active_run().info.run_id),
        data=X_test,
        targets=y_test,
        model_type="classifier"
    )
    
    # Tag the dataset version
    mlflow.set_tag("eval_dataset_version", "v1.0")
    mlflow.log_param("eval_dataset_size", len(X_test))
```

---

## Inference Testing

### Q22: How do you serve a model locally for testing?
**A:**
```bash
# Serve model from a run
mlflow models serve \
    --model-uri runs:/<run_id>/model \
    --port 5001 \
    --env-manager conda

# Or serve registered model
mlflow models serve \
    --model-uri models:/CustomerChurn/Production \
    --port 5001
```

**This starts a REST API server at `http://localhost:5001`**

### Q23: How do you test the model REST API endpoint?
**A:**
**Using curl:**
```bash
# For pandas DataFrame input (column-based)
curl -X POST http://localhost:5001/invocations \
    -H 'Content-Type: application/json' \
    -d '{
        "dataframe_split": {
            "columns": ["age", "balance", "duration"],
            "data": [[35, 5000, 120], [45, 10000, 200]]
        }
    }'
```

**Using Python requests:**
```python
import requests
import pandas as pd

# Prepare data
data = pd.DataFrame({
    "age": [35, 45],
    "balance": [5000, 10000],
    "duration": [120, 200]
})

# Convert to MLflow format
payload = {
    "dataframe_split": {
        "columns": data.columns.tolist(),
        "data": data.values.tolist()
    }
}

# Make request
response = requests.post(
    "http://localhost:5001/invocations",
    json=payload,
    headers={"Content-Type": "application/json"}
)

predictions = response.json()
print(predictions)  # [0, 1]
```

### Q24: How do you test batch inference?
**A:**
```python
import mlflow

# Load model
model = mlflow.pyfunc.load_model("runs:/<run_id>/model")

# Batch prediction on large dataset
chunk_size = 10000
predictions = []

for i in range(0, len(large_df), chunk_size):
    chunk = large_df.iloc[i:i+chunk_size]
    chunk_preds = model.predict(chunk)
    predictions.extend(chunk_preds)

# Save results
results_df = pd.DataFrame({
    'id': large_df['id'],
    'prediction': predictions
})
results_df.to_csv("batch_predictions.csv", index=False)
```

### Q25: What's the difference between `predict()` and `predict_proba()` when loading models?
**A:**
```python
# Load model
model = mlflow.sklearn.load_model("runs:/<run_id>/model")

# Class predictions (0 or 1)
predictions = model.predict(X_test)  
# Output: [0, 1, 1, 0, ...]

# Probability scores
probabilities = model.predict_proba(X_test)
# Output: [[0.8, 0.2], [0.3, 0.7], ...]  (probability for each class)

# For pyfunc flavor
model_pyfunc = mlflow.pyfunc.load_model("runs:/<run_id>/model")

# Only predict() is available (what it returns depends on how model was created)
predictions = model_pyfunc.predict(X_test)
```

**Note:** `pyfunc` models only have `predict()`. Use flavor-specific loaders (`mlflow.sklearn.load_model()`) if you need methods like `predict_proba()`.

---

## Common Patterns

### Q26: What's the complete pattern for logging a model with all best practices?
**A:**
```python
import mlflow
from mlflow.models import infer_signature
import pandas as pd

mlflow.set_experiment("customer_churn")

with mlflow.start_run(run_name="rf_best_model"):
    # 1. Train model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    
    # 2. Make predictions for signature
    predictions = model.predict(X_train)
    
    # 3. Create signature
    signature = infer_signature(X_train, predictions)
    
    # 4. Create input example
    input_example = X_train.iloc[:3]
    
    # 5. Log model with all metadata
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=signature,
        input_example=input_example,
        registered_model_name="CustomerChurnModel"  # Auto-register
    )
    
    # 6. Log metrics
    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)
    
    # 7. Evaluate and log results
    eval_result = mlflow.evaluate(
        model=f"runs:/{mlflow.active_run().info.run_id}/model",
        data=X_test,
        targets=y_test,
        model_type="classifier"
    )
```

---

**You're now ready to move to Phase 2.5: MLflow Deployment & Serving! 🚀**
