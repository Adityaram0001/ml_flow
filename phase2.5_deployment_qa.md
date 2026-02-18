# Phase 2.5: MLflow Deployment & Serving - Q&A Guide

## Serving Options

### Q1: What's the difference between local serving and production deployment?
**A:**
| Aspect | Local Serving | Production Deployment |
|--------|--------------|---------------------|
| **Purpose** | Testing, development | Real user traffic |
| **Scale** | Single machine | Auto-scaling, load balanced |
| **Command** | `mlflow models serve` | Deploy to cloud platform |
| **Availability** | Developer's machine | 24/7 cloud infrastructure |
| **Security** | None | Authentication, HTTPS |

**Local serving** = Quick testing
**Production deployment** = Real application

### Q2: How do you serve a model locally?
**A:**
```bash
# Basic serving
mlflow models serve \
    --model-uri runs:/<run_id>/model \
    --port 5001

# With specific Python environment
mlflow models serve \
    --model-uri models:/MyModel/Production \
    --port 5001 \
    --env-manager conda  # or virtualenv

# With custom host (accessible from network)
mlflow models serve \
    --model-uri runs:/<run_id>/model \
    --host 0.0.0.0 \
    --port 5001
```

The model is now available at `http://localhost:5001/invocations`

### Q3: What is Docker containerization and why use it for models?
**A:** Docker packages your model with all dependencies into a container that runs identically anywhere.

**Why use Docker:**
- ✅ **Consistency:** Works same on laptop, server, cloud
- ✅ **Isolation:** Doesn't conflict with other applications
- ✅ **Portability:** Easy to deploy anywhere
- ✅ **Versioning:** Entire environment is versioned

**Build Docker image:**
```bash
mlflow models build-docker \
    --model-uri runs:/<run_id>/model \
    --name my-model:v1

# Run the container
docker run -p 5001:8080 my-model:v1
```

### Q4: What are the different deployment targets?
**A:**
1. **REST API:** Real-time predictions via HTTP
   - Use: Web apps, mobile apps making one-off predictions
   - Latency: Milliseconds to seconds

2. **Batch Inference:** Process large datasets offline
   - Use: Daily/weekly scoring of entire customer base
   - Latency: Minutes to hours (but processes millions)

3. **Streaming:** Real-time processing of data streams
   - Use: Fraud detection, IoT sensor data
   - Latency: Sub-second

**Choose based on your use case!**

---

## Deployment Platforms

### Q5: How do you deploy to AWS SageMaker?
**A:**
```python
import mlflow.sagemaker

# Deploy model to SageMaker
mlflow.sagemaker.deploy(
    app_name="my-model-endpoint",
    model_uri="models:/MyModel/Production",
    region_name="us-west-2",
    mode="create",  # or "replace" to update
    instance_type="ml.m5.large",
    instance_count=2  # For load balancing
)
```

**What this does:**
1. Creates SageMaker endpoint
2. Auto-scales based on traffic
3. Provides HTTPS endpoint
4. Handles authentication

**Get predictions:**
```python
import mlflow.sagemaker
import pandas as pd

# Production endpoint
endpoint = mlflow.sagemaker.get_deployed_model("my-model-endpoint")

# Make prediction
data = pd.DataFrame({"age": [35], "balance": [5000]})
prediction = mlflow.sagemaker.predict(
    endpoint_name="my-model-endpoint",
    data=data
)
```

### Q6: How do you deploy to Azure ML?
**A:**
```python
import mlflow.azureml
from azureml.core import Workspace
from azureml.core.webservice import AciWebservice

# Connect to Azure workspace
workspace = Workspace.from_config()

# Deploy configuration
aci_config = AciWebservice.deploy_configuration(
    cpu_cores=1,
    memory_gb=1,
    auth_enabled=True
)

# Deploy model
service = mlflow.azureml.deploy(
    model_uri="models:/MyModel/Production",
    workspace=workspace,
    deployment_config=aci_config,
    service_name="mymodel-service"
)

# Get scoring URI
print(service.scoring_uri)
```

### Q7: What is KServe and when should you use it?
**A:** KServe is Kubernetes-native model serving for cloud environments.

**Use KServe when you:**
- Already use Kubernetes
- Need auto-scaling
- Want framework-agnostic serving
- Deploy many models

**Example deployment:**
```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: my-model
spec:
  predictor:
    mlflow:
      storageUri: s3://my-bucket/mlflow-artifacts/<run_id>/model
      runtimeVersion: 1.0.0
```

**Benefits:**
- Auto-scaling (0 to thousands of replicas)
- Canary deployments
- GPU support
- Multi-framework

### Q8: What is the MLflow Deployments CLI?
**A:** Unified command-line interface for model deployment across platforms.

**Common commands:**
```bash
# Create deployment
mlflow deployments create \
    --target sagemaker \
    --name my-model \
    --model-uri models:/MyModel/Production \
    --config deployment_config.json

# Update deployment
mlflow deployments update \
    --target sagemaker \
    --name my-model \
    --model-uri models:/MyModel/2

# Get deployment info
mlflow deployments get --target sagemaker --name my-model

# Delete deployment
mlflow deployments delete --target sagemaker --name my-model

# List all deployments
mlflow deployments list --target sagemaker
```

---

## Serving Infrastructure

### Q9: What is MLServer and how is it different from mlflow serve?
**A:**
| Feature | `mlflow serve` | MLServer |
|---------|---------------|----------|
| **Frameworks** | MLflow models only | MLflow, TensorFlow, PyTorch, Scikit-learn, XGBoost |
| **Protocol** | REST only | REST + gRPC |
| **Performance** | Good | Optimized (async, batching) |
| **Production** | Basic | Production-ready (metrics, health checks) |

**Use MLServer for:**
- Production deployments
- High throughput needs
- gRPC support
- Advanced features (adaptive batching, model explainability)

**Deploy with MLServer:**
```bash
# Install MLServer
pip install mlserver mlserver-mlflow

# Serve model
mlserver start \
    --models-dir /path/to/models
```

### Q10: What is TorchServe and when should you use it?
**A:** TorchServe is PyTorch's official model serving solution.

**Use TorchServe when:**
- Your model is PyTorch
- Need advanced PyTorch features (e.g., custom handlers)
- Want PyTorch-specific optimizations
- Deploy computer vision/NLP models

**Example with MLflow:**
```python
# Log PyTorch model
mlflow.pytorch.log_model(
    pytorch_model=model,
    artifact_path="model",
    registered_model_name="PyTorchModel"
)

# Export for TorchServe
mlflow.pytorch.export_model(
    model_uri="models:/PyTorchModel/1",
    output_path="torchserve_model"
)
```

### Q11: How do you set up A/B testing with MLflow?
**A:** Deploy two models (Champion vs Challenger) and split traffic.

**Pattern 1: Application-level splitting**
```python
import random
import mlflow.pyfunc

# Load both models
champion = mlflow.pyfunc.load_model("models:/MyModel/Production")
challenger = mlflow.pyfunc.load_model("models:/MyModel/Staging")

def predict(data):
    # 90% traffic to champion, 10% to challenger
    if random.random() < 0.9:
        prediction = champion.predict(data)
        model_version = "champion"
    else:
        prediction = challenger.predict(data)
        model_version = "challenger"
    
    # Log which model was used
    log_prediction(data, prediction, model_version)
    return prediction
```

**Pattern 2: Infrastructure-level (SageMaker)**
```python
import boto3

client = boto3.client('sagemaker')

# Create endpoint with traffic splitting
client.update_endpoint(
    EndpointName='my-model',
    EndpointConfigName='multi-variant-config'
)

# Configure variants
variants = [
    {
        'VariantName': 'champion',
        'ModelName': 'model-v1',
        'InitialInstanceCount': 2,
        'InitialVariantWeight': 90  # 90% traffic
    },
    {
        'VariantName': 'challenger',
        'ModelName': 'model-v2',
        'InitialInstanceCount': 1,
        'InitialVariantWeight': 10  # 10% traffic
    }
]
```

### Q12: What's the difference between Champion and Challenger deployment?
**A:**
| Role | Champion | Challenger |
|------|----------|-----------|
| **Traffic** | Majority (90%+) | Minority (10%-) |
| **Status** | Proven, reliable | New, being tested |
| **Risk** | Low | Higher |
| **Purpose** | Serve users | Gather real-world data |

**Workflow:**
1. Champion serves most traffic
2. Challenger tested on small portion
3. Monitor metrics for both
4. If challenger performs better → promote to champion
5. Gradual traffic shift (10% → 25% → 50% → 100%)

### Q13: What are canary deployments?
**A:** Gradual rollout of new model version to minimize risk.

**Example timeline:**
- **Hour 0:** New model gets 5% traffic
- **Hour 1:** If metrics good → 10% traffic
- **Hour 2:** If metrics good → 25% traffic
- **Hour 4:** If metrics good → 50% traffic
- **Hour 8:** If metrics good → 100% traffic (full release)

**If metrics degrade at any point → rollback immediately**

**Implementation:**
```python
def canary_deployment(champion_uri, challenger_uri):
    champion = mlflow.pyfunc.load_model(champion_uri)
    challenger = mlflow.pyfunc.load_model(challenger_uri)
    
    # Start with 5% canary traffic
    canary_percentage = 5
    
    for hour in range(24):
        # Route traffic
        if random.random() * 100 < canary_percentage:
            model = challenger
        else:
            model = champion
        
        # Monitor metrics
        metrics = monitor_performance()
        
        if metrics['error_rate'] < threshold:
            # Increase canary traffic
            canary_percentage = min(100, canary_percentage * 2)
        else:
            # Rollback
            canary_percentage = 0
            break
```

---

## Production Best Practices

### Q14: How do you containerize a model for production?
**A:**
```bash
# Method 1: MLflow build-docker (easiest)
mlflow models build-docker \
    --model-uri models:/MyModel/Production \
    --name mymodel:v1 \
    --enable-mlserver  # Optional: use MLServer

# Method 2: Custom Dockerfile
cat > Dockerfile <<EOF
FROM python:3.9-slim

# Install dependencies
RUN pip install mlflow boto3 scikit-learn

# Copy model artifacts
COPY model /opt/ml/model

# Serve model
CMD mlflow models serve \
    --model-uri /opt/ml/model \
    --host 0.0.0.0 \
    --port 8080 \
    --no-conda
EOF

docker build -t mymodel:v1 .
```

**Test the container:**
```bash
# Run container
docker run -p 8080:8080 mymodel:v1

# Test prediction
curl -X POST http://localhost:8080/invocations \
    -H 'Content-Type: application/json' \
    -d '{"dataframe_split": {"columns": ["age"], "data": [[35]]}}'
```

### Q15: What health checks should you implement?
**A:** Two types of health checks:

**1. Readiness Probe:** Is the model loaded and ready?
```python
from flask import Flask, jsonify

app = Flask(__name__)
model = None

@app.route('/health/ready')
def readiness():
    if model is not None:
        return jsonify({"status": "ready"}), 200
    else:
        return jsonify({"status": "loading"}), 503

# Load model
model = mlflow.pyfunc.load_model("models:/MyModel/Production")
```

**2. Liveness Probe:** Is the service still running?
```python
@app.route('/health/live')
def liveness():
    return jsonify({"status": "alive"}), 200
```

**Kubernetes configuration:**
```yaml
livenessProbe:
  httpGet:
    path: /health/live
    port: 8080
  initialDelaySeconds: 10
  periodSeconds: 30

readinessProbe:
  httpGet:
    path: /health/ready
    port: 8080
  initialDelaySeconds: 5
  periodSeconds: 10
```

### Q16: How do you set up monitoring for deployed models?
**A:**
```python
import mlflow
import time
from prometheus_client import Counter, Histogram

# Metrics
prediction_counter = Counter('predictions_total', 'Total predictions made')
prediction_latency = Histogram('prediction_latency_seconds', 'Prediction latency')
error_counter = Counter('prediction_errors_total', 'Total prediction errors')

def predict_with_monitoring(model, data):
    # Track request
    prediction_counter.inc()
    
    # Measure latency
    start_time = time.time()
    
    try:
        # Make prediction
        prediction = model.predict(data)
        
        # Log to MLflow tracking
        with mlflow.start_run(run_name="inference"):
            mlflow.log_metric("latency_ms", (time.time() - start_time) * 1000)
            mlflow.log_param("model_version", "v1")
            mlflow.log_metric("batch_size", len(data))
        
        return prediction
        
    except Exception as e:
        error_counter.inc()
        raise e
    finally:
        prediction_latency.observe(time.time() - start_time)
```

### Q17: What's the difference between synchronous and asynchronous inference?
**A:**
| Aspect | Synchronous | Asynchronous |
|--------|------------|-------------|
| **Request/Response** | Wait for response | Get job ID, check later |
| **Use Case** | Real-time (web apps) | Batch processing |
| **Latency** | Low (milliseconds) | High (minutes-hours) |
| **Throughput** | Lower | Higher |
| **Example** | Fraud detection on checkout | Daily customer scoring |

**Sync Example:**
```python
prediction = model.predict(data)  # Blocks until done
return prediction  # Immediate response
```

**Async Example:**
```python
# Submit job
job_id = submit_batch_job(data)
return {"job_id": job_id, "status": "processing"}

# Client polls for results
# GET /jobs/{job_id}
# Returns: {"status": "complete", "results": [...]}
```

---

## Common Patterns

### Q18: What's the complete pattern for deploying a model to production?
**A:**
```python
import mlflow
import mlflow.sagemaker

# 1. Transition model to Production in registry
from mlflow import MlflowClient
client = MlflowClient()

client.transition_model_version_stage(
    name="MyModel",
    version=5,
    stage="Production"
)

# 2. Build Docker image for consistency
import subprocess
subprocess.run([
    "mlflow", "models", "build-docker",
    "--model-uri", "models:/MyModel/Production",
    "--name", "mymodel:v5"
])

# 3. Test locally first
subprocess.run([
    "docker", "run", "-p", "8080:8080", "mymodel:v5"
])

# Run integration tests
# ... test with sample data ...

# 4. Deploy to cloud
mlflow.sagemaker.deploy(
    app_name="mymodel-prod",
    model_uri="models:/MyModel/Production",
    region_name="us-west-2",
    instance_type="ml.m5.xlarge",
    instance_count=2
)

# 5. Set up monitoring
# - CloudWatch metrics
# - Log aggregation
# - Alerting

# 6. Create rollback plan
client.set_tag("models:/MyModel/Production", "previous_version", "4")
```

---

**You're now ready to move to Phase 3: Model Registry! 🚀**
