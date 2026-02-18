# Phase 3: Model Registry - Q&A Guide

## Core Registry Concepts

### Q1: What is the Model Registry and why do you need it?
**A:** The Model Registry is a centralized catalog for managing the full lifecycle of MLflow Models.

**Problems it solves:**
- ❌ "Which model version is in production?"
- ❌ "Who approved this model for deployment?"
- ❌ "What data was this model trained on?"
- ❌ "Can we rollback to the previous version?"

**With Registry:**
- ✅ Single source of truth for all models
- ✅ Version control for models
- ✅ Lifecycle stage tracking (Staging → Production)
- ✅ Collaboration and governance

### Q2: What's the difference between a Run and a Registered Model?
**A:**
| Run | Registered Model |
|-----|-----------------|
| One experiment execution | Named collection of model versions |
| Temporary (can be deleted) | Permanent (versioned catalog) |
| In an Experiment | In the Registry |
| Example: "Run abc123" | Example: "CustomerChurnModel" |

**Analogy:** Run = Draft document, Registered Model = Published version in library

### Q3: How do you register a model?
**A:** Three methods:

**Method 1: During logging (recommended)**
```python
with mlflow.start_run():
    model = train_model()
    
    # Log and register in one step
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        registered_model_name="CustomerChurnModel"  # Auto-registers
    )
```

**Method 2: After training**
```python
# Train and log first
with mlflow.start_run() as run:
    model = train_model()
    mlflow.sklearn.log_model(model, "model")
    run_id = run.info.run_id

# Register later
model_uri = f"runs:/{run_id}/model"
mlflow.register_model(model_uri, "CustomerChurnModel")
```

**Method 3: Programmatically with MlflowClient**
```python
from mlflow import MlflowClient
client = MlflowClient()

# Create registered model first
client.create_registered_model(
    name="CustomerChurnModel",
    description="Predicts customer churn probability"
)

# Add version
client.create_model_version(
    name="CustomerChurnModel",
    source=f"runs:/{run_id}/model",
    run_id=run_id
)
```

### Q4: What happens when you register the same model name multiple times?
**A:** MLflow auto-increments the version number.

**Example:**
```python
# First registration → Version 1
mlflow.register_model(model_uri, "MyModel")  # Creates Version 1

# Second registration → Version 2
mlflow.register_model(model_uri2, "MyModel")  # Creates Version 2

# Third registration → Version 3
mlflow.register_model(model_uri3, "MyModel")  # Creates Version 3
```

**Each version is independent and immutable.**

---

## Versioning & Aliases

### Q5: What are model versions?
**A:** Each registration creates a new immutable version.

**Example:**
```
Model: "CustomerChurnModel"
├── Version 1 (from Run abc123) - Trained on Jan 2024 data
├── Version 2 (from Run def456) - Trained on Feb 2024 data
├── Version 3 (from Run ghi789) - Trained on Mar 2024 data
└── Version 4 (from Run jkl012) - Trained on Apr 2024 data
```

**Access specific version:**
```python
# Load version 2
model = mlflow.pyfunc.load_model("models:/CustomerChurnModel/2")

# Load version 4
model = mlflow.pyfunc.load_model("models:/CustomerChurnModel/4")
```

### Q6: What are aliases and why use them instead of hardcoded versions?
**A:** Aliases are human-readable pointers to specific model versions.

**Problem with hardcoded versions:**
```python
# Bad: Hardcoded version
model = mlflow.pyfunc.load_model("models:/MyModel/5")
# What if version 6 is better? Need to change code!
```

**Solution with aliases:**
```python
# Good: Use alias
model = mlflow.pyfunc.load_model("models:/MyModel@champion")
# Update alias → no code changes needed
```

**Common alias patterns:**
- `@champion` - Best performing model
- `@challenger` - Model being tested
- `@production` - Currently deployed
- `@latest` - Most recent version

### Q7: How do you create and update aliases?
**A:**
```python
from mlflow import MlflowClient
client = MlflowClient()

# Set alias on version 5
client.set_registered_model_alias(
    name="MyModel",
    alias="champion",
    version=5
)

# Load using alias
model = mlflow.pyfunc.load_model("models:/MyModel@champion")

# Update alias to point to version 6
client.set_registered_model_alias(
    name="MyModel",
    alias="champion",
    version=6
)

# Same loading code, but now gets version 6!
model = mlflow.pyfunc.load_model("models:/MyModel@champion")

# Delete alias
client.delete_registered_model_alias("MyModel", "champion")
```

### Q8: What are tags in the registry and how do you use them?
**A:** Tags are key-value metadata for organization and filtering.

**Use cases:**
- Model metadata: `task_type: classification`, `framework: pytorch`
- Compliance: `pii_data: no`, `gdpr_compliant: yes`
- Business context: `team: fraud`, `customer: acme_corp`
- Technical info: `training_data_version: v2.1`

**Add tags:**
```python
from mlflow import MlflowClient
client = MlflowClient()

# Tag the registered model
client.set_registered_model_tag(
    name="MyModel",
    key="task_type",
    value="binary_classification"
)

# Tag a specific version
client.set_model_version_tag(
    name="MyModel",
    version=5,
    key="data_version",
    value="2024-Q1"
)

client.set_model_version_tag(
    name="MyModel",
    version=5,
    key="approved_by",
    value="john.doe@company.com"
)
```

---

## Lifecycle Management

### Q9: What are the model lifecycle stages?
**A:** Four stages:

| Stage | Meaning | Use Case |
|-------|---------|----------|
| **None** | Just registered | Initial state |
| **Staging** | Being tested | UAT, canary deployment |
| **Production** | Live deployment | Serving real traffic |
| **Archived** | Retired | Old/deprecated models |

**Workflow:**
```
None → Staging → Production → Archived
  ↓        ↓           ↓
 (skip to Production) (rollback)
```

### Q10: How do you transition model stages?
**A:**
```python
from mlflow import MlflowClient
client = MlflowClient()

# Promote version 5 to Staging
client.transition_model_version_stage(
    name="MyModel",
    version=5,
    stage="Staging"
)

# After testing, promote to Production
client.transition_model_version_stage(
    name="MyModel",
    version=5,
    stage="Production",
    archive_existing_versions=True  # Auto-archive old Production version
)

# Retire old model
client.transition_model_version_stage(
    name="MyModel",
    version=4,
    stage="Archived"
)
```

### Q11: How do you load models by stage?
**A:**
```python
# Load current Production model
prod_model = mlflow.pyfunc.load_model("models:/MyModel/Production")

# Load Staging model for testing
staging_model = mlflow.pyfunc.load_model("models:/MyModel/Staging")

# Compare performance
prod_score = evaluate(prod_model, test_data)
staging_score = evaluate(staging_model, test_data)

if staging_score > prod_score:
    # Promote staging to production
    client.transition_model_version_stage(
        name="MyModel",
        version=staging_version_number,
        stage="Production"
    )
```

### Q12: How do you compare model versions?
**A:**
```python
from mlflow import MlflowClient
import pandas as pd

client = MlflowClient()

# Get all versions
versions = client.search_model_versions("name='MyModel'")

# Extract metrics
comparison_data = []
for v in versions:
    run = client.get_run(v.run_id)
    comparison_data.append({
        'version': v.version,
        'stage': v.current_stage,
        'accuracy': run.data.metrics.get('accuracy'),
        'f1_score': run.data.metrics.get('f1_score'),
        'created_at': v.creation_timestamp
    })

df = pd.DataFrame(comparison_data)
print(df.sort_values('accuracy', ascending=False))

# Output:
#  version      stage  accuracy  f1_score      created_at
#        5 Production      0.95      0.94  1234567890000
#        4   Archived      0.92      0.91  1234567880000
#        3   Archived      0.89      0.88  1234567870000
```

---

## Advanced Registry Features

### Q13: What is model lineage and how do you track it?
**A:** Model lineage tracks the origin and dependencies of a model.

**What to track:**
- Which data was used (version, source)
- Which code version (git commit)
- Parent models (for ensembles)
- Training pipeline steps

**Example:**
```python
with mlflow.start_run() as run:
    # Track data lineage
    mlflow.log_param("data_source", "s3://bucket/train_data_v2.csv")
    mlflow.log_param("data_hash", "abc123...")
    mlflow.log_param("data_version", "2024-Q1")
    
    # Track code lineage
    mlflow.log_param("git_commit", "abc123def")
    mlflow.log_param("git_branch", "main")
    
    # Track parent models (for ensemble)
    mlflow.set_tag("parent_model_1", "models:/Model1/5")
    mlflow.set_tag("parent_model_2", "models:/Model2/3")
    
    # Train and register
    model = train_ensemble()
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="EnsembleModel"
    )
```

### Q14: How do you implement model approval workflows?
**A:** Use tags and comments to track approvals.

**Example workflow:**
```python
from mlflow import MlflowClient
client = MlflowClient()

# Step 1: Data scientist registers model
with mlflow.start_run():
    model = train_model()
    mlflow.sklearn.log_model(model, "model", registered_model_name="MyModel")

# Step 2: Set approval status
version = 5
client.set_model_version_tag("MyModel", version, "approval_status", "pending")
client.set_model_version_tag("MyModel", version, "requested_by", "data_scientist@company.com")

# Step 3: Reviewer adds comments
client.update_model_version(
    name="MyModel",
    version=version,
    description="Model shows 5% improvement. Approved for staging testing."
)
client.set_model_version_tag("MyModel", version, "reviewed_by", "ml_lead@company.com")
client.set_model_version_tag("MyModel", version, "approval_status", "approved")

# Step 4: Promote to Staging
client.transition_model_version_stage("MyModel", version, "Staging")

# Step 5: After testing, production approval
client.set_model_version_tag("MyModel", version, "prod_approved_by", "director@company.com")
client.transition_model_version_stage("MyModel", version, "Production")
```

### Q15: What are Registry Webhooks and what can you do with them?
**A:** Webhooks trigger actions when registry events occur.

**Events:**
- Model registered
- Model version created
- Model transitioned to stage
- Model deleted

**Use cases:**
1. **Auto-deployment:** When model → Production, trigger deployment
2. **Notifications:** Slack/email when new model registered
3. **CI/CD:** Trigger tests when model → Staging
4. **Audit logging:** Track all registry changes

**Example:**
```python
from mlflow.utils.rest_utils import http_request
import json

# Create webhook
# POST request to MLflow
http_request(
    host_creds=...,
    endpoint="/api/2.0/mlflow/registry-webhooks/create",
    method="POST",
    json_body={
        "events": ["MODEL_VERSION_TRANSITIONED_STAGE"],
        "description": "Deploy when model → Production",
        "status": "ACTIVE",
        "http_url_spec": {
            "url": "https://company.com/deploy-webhook"
        }
    }
)
```

**Webhook handler (on your server):**
```python
from flask import Flask, request

app = Flask(__name__)

@app.route('/deploy-webhook', methods=['POST'])
def handle_webhook():
    data = request.json
    
    # Check if transitioned to Production
    if data['to_stage'] == 'Production':
        model_name = data['model_name']
        version = data['version']
        
        # Trigger deployment
        deploy_model(model_name, version)
        
    return {"status": "ok"}
```

### Q16: How do you add rich descriptions and documentation?
**A:**
```python
from mlflow import MlflowClient
client = MlflowClient()

# Add description to registered model
client.update_registered_model(
    name="MyModel",
    description="""
# Customer Churn Prediction Model

## Overview
Predicts probability of customer churn in next 30 days.

## Performance
- Accuracy: 95%
- Recall: 92%
- Precision: 94%

## Deployment
- Endpoint: https://api.company.com/predict/churn
- SLA: < 100ms
- Throughput: 1000 req/sec

## Training Data
- Source: customer_data_2024_q1
- Samples: 1M
- Features: 50

## Contact
- Owner: data-science-team@company.com
- On-call: +1-555-0100
    """
)

# Add version-specific documentation
client.update_model_version(
    name="MyModel",
    version=5,
    description="""
Version 5 - Released 2024-03-15

**Changes from v4:**
- Added 10 new features from user behavior
- Improved handling of edge cases
- 3% accuracy improvement

**Testing:**
- A/B test results: 2% lift in retention
- Canary deployment: No production issues

**Approval:**
- Code review: @john_doe
- Model review: @jane_smith
- Business approval: @director
    """
)
```

---

## Common Patterns

### Q17: What's the complete pattern for promoting a model to production?
**A:**
```python
from mlflow import MlflowClient
import mlflow

client = MlflowClient()

# 1. Train and register model
with mlflow.start_run() as run:
    model = train_model()
    
    # Log comprehensive metadata
    mlflow.log_params({"learning_rate": 0.01, "max_depth": 5})
    mlflow.log_metrics({"accuracy": 0.95, "f1": 0.94})
    mlflow.log_param("data_version", "2024-Q1")
    
    # Register model
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="ChurnModel"
    )
    
    run_id = run.info.run_id

# 2. Get version number
versions = client.search_model_versions(f"run_id='{run_id}'")
version = versions[0].version

# 3. Add documentation
client.update_model_version(
    name="ChurnModel",
    version=version,
    description="Q1 2024 model with improved features"
)

# 4. Tag for tracking
client.set_model_version_tag("ChurnModel", version, "data_version", "2024-Q1")
client.set_model_version_tag("ChurnModel", version, "approved_by", "john@company.com")

# 5. Promote to Staging
client.transition_model_version_stage(
    name="ChurnModel",
    version=version,
    stage="Staging"
)

# 6. Test in staging (manual or automated)
staging_model = mlflow.pyfunc.load_model("models:/ChurnModel/Staging")
test_results = run_integration_tests(staging_model)

# 7. If tests pass, promote to Production
if test_results['success']:
    client.transition_model_version_stage(
        name="ChurnModel",
        version=version,
        stage="Production",
        archive_existing_versions=True  # Archive old production models
    )
    
    # 8. Set production alias
    client.set_registered_model_alias(
        name="ChurnModel",
        alias="champion",
        version=version
    )
```

### Q18: How do you handle rollback scenarios?
**A:**
```python
from mlflow import MlflowClient

client = MlflowClient()

# Save current production version before deploying new one
current_prod = client.get_latest_versions("MyModel", stages=["Production"])[0]
current_version = current_prod.version

# Tag it as rollback candidate
client.set_model_version_tag(
    "MyModel", 
    current_version, 
    "rollback_candidate", 
    "true"
)

# Deploy new version
client.transition_model_version_stage("MyModel", new_version, "Production")

# --- If issues occur in production ---

# Rollback: Find previous production version
rollback_version = None
for v in client.search_model_versions("name='MyModel'"):
    if v.tags.get("rollback_candidate") == "true":
        rollback_version = v.version
        break

# Rollback to previous version
if rollback_version:
    client.transition_model_version_stage(
        "MyModel",
        rollback_version,
        "Production"
    )
    
    # Archive problematic version
    client.transition_model_version_stage(
        "MyModel",
        new_version,
        "Archived"
    )
```

---

**You're now ready to move to Phase 4: MLflow Projects! 🚀**
