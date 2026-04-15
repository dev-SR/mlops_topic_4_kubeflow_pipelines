# Kubeflow Pipeline, the Task Orchestrator

- [Kubeflow Pipeline, the Task Orchestrator](#kubeflow-pipeline-the-task-orchestrator)
  - [Core Concepts](#core-concepts)
    - [Components](#components)
    - [Pipelines](#pipelines)
    - [Parameters and Artifacts](#parameters-and-artifacts)
      - [**Artifacts Deep Dive**](#artifacts-deep-dive)
      - [**Artifact Usage Patterns**](#artifact-usage-patterns)
  - [Example 1: Hello World Pipeline](#example-1-hello-world-pipeline)
    - [Complete Code](#complete-code)
    - [Breakdown](#breakdown)
      - [Component Definition](#component-definition)
      - [Pipeline Definition](#pipeline-definition)
      - [Compilation](#compilation)
      - [Execution](#execution)
  - [Example 2: ML Training Pipeline {#example-2}](#example-2-ml-training-pipeline-example-2)
    - [Architecture Overview](#architecture-overview)
    - [Component 1: Data Generation](#component-1-data-generation)
    - [Component 2: Model Training](#component-2-model-training)
    - [Component 3: Model Evaluation](#component-3-model-evaluation)
    - [Component 4: Output Result](#component-4-output-result)
    - [Pipeline Definition](#pipeline-definition-1)
    - [Execution](#execution-1)
  - [🧹 Clean up failed runs](#-clean-up-failed-runs)
  - [Troubleshoot](#troubleshoot)

**Kubeflow Pipelines (KFP)** is a platform for building and deploying portable, scalable machine learning workflows based on Docker containers. It allows you to:
- Orchestrate complex ML workflows
- Reuse components across pipelines
- Track experiments and metrics
- Visualize pipeline execution

Key Benefits:
- **Portability**: Runs on any Kubernetes cluster
- **Reproducibility**: Containerized steps ensure consistency
- **Scalability**: Distributed execution support
- **Visual UI**: Track progress in Kubeflow Dashboard


## Core Concepts

### Components

A **component** is a self-contained unit of execution (essentially a containerized function).

**Key characteristics:**
- Isolated environment (Docker container)
- Defined inputs and outputs
- Reusable across pipelines

**Decorator**: `@dsl.component`

```python
@dsl.component
def my_function(input_param: type) -> type:
    # Logic here
    return result
```

### Pipelines

A **pipeline** orchestrates multiple components into a workflow DAG (Directed Acyclic Graph).

**Decorator**: `@dsl.pipeline`

```python
@dsl.pipeline(name="my-pipeline")
def my_pipeline():
    step1 = component1()
    step2 = component2(data=step1.output)
```

### Parameters and Artifacts

| Type           | Description                         | Use Case                      | Runtime Behavior                                                                             |
| -------------- | ----------------------------------- | ----------------------------- | -------------------------------------------------------------------------------------------- |
| **Parameters** | Simple primitive values             | Configuration, metrics, flags | Passed as command-line arguments; stored in metadata store                                   |
| **Artifacts**  | Files/datasets passed between steps | Data files, models, datasets  | Automatic upload to object storage (MinIO/S3/GCS); mounted as files in downstream containers |

---

#### **Artifacts Deep Dive**

Artifacts are **persistent files** automatically managed by Kubeflow Pipelines. When a component produces an artifact, KFP:
1. Automatically uploads the file to the configured object storage (MinIO, S3, GCS)
2. Generates a unique path accessible via `.path` attribute
3. Mounts the artifact in downstream containers that declare it as `Input`

**Key Artifact Types:**

| Type                    | Import                                      | Purpose                  | Example Usage               |
| ----------------------- | ------------------------------------------- | ------------------------ | --------------------------- |
| `Dataset`               | `from kfp.dsl import Dataset`               | Tabular/structured data  | CSV, Parquet, TFRecords     |
| `Model`                 | `from kfp.dsl import Model`                 | Serialized ML models     | .pkl, .joblib, .h5, .pt     |
| `Metrics`               | `from kfp.dsl import Metrics`               | Key-value scalar metrics | Accuracy, loss, precision   |
| `ClassificationMetrics` | `from kfp.dsl import ClassificationMetrics` | Confusion matrices & ROC | sklearn confusion matrix    |
| `HTML`                  | `from kfp.dsl import HTML`                  | Rich visualizations      | Reports, plots, dashboards  |
| `Markdown`              | `from kfp.dsl import Markdown`              | Documentation            | Experiment notes, summaries |
| `Artifact`              | `from kfp.dsl import Artifact`              | Generic files            | Custom formats, logs        |

---

#### **Artifact Usage Patterns**

> **Pattern 1: Dataset (Data Passing)**

```python
@dsl.component(
    base_image="python:3.11",
    packages_to_install=["pandas"]
)
def preprocess(
    raw_data: Input[Dataset],      # Receives dataset from upstream
    clean_data: Output[Dataset]     # Produces processed dataset
):
    import pandas as pd
    
    # Read from automatically mounted path
    df = pd.read_csv(raw_data.path)
    
    # Process...
    df_clean = df.dropna()
    
    # Write to output path (auto-uploaded to storage)
    df_clean.to_csv(clean_data.path, index=False)
```

> **Pattern 2: Model (Serialization)**

```python
@dsl.component(
    packages_to_install=["joblib", "scikit-learn"]
)
def train(
    train_data: Input[Dataset],
    model: Output[Model]           # Specialized type for ML models
):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    
    # Training logic...
    clf = RandomForestClassifier()
    clf.fit(X, y)
    
    # Save to model.path (KFP tracks this as a Model artifact)
    joblib.dump(clf, model.path)
    
    # Optional: Add metadata visible in UI
    model.metadata["framework"] = "sklearn"
    model.metadata["version"] = "1.2.0"
```

> **Pattern 3: Metrics (Dashboard Integration)**

```python
@dsl.component
def evaluate(
    test_data: Input[Dataset],
    model: Input[Model],
    metrics: Output[Metrics]        # Appears in KFP UI "Metrics" tab
) -> float:                         # Can also return primitive values
    from sklearn.metrics import accuracy_score, f1_score
    
    # Load and predict...
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    # Log to Kubeflow Dashboard (visible in Run UI)
    metrics.log_metric("accuracy", acc)
    metrics.log_metric("f1_score", f1)
    metrics.log_metric("model_size_mb", 12.5)
    
    return acc  # Also available as task.output
```

> **Pattern 4: ClassificationMetrics (Confusion Matrix)**

```python
@dsl.component(packages_to_install=["sklearn"])
def evaluate_classification(
    y_true_path: Input[Dataset],
    y_pred_path: Input[Dataset],
    metrics: Output[ClassificationMetrics]
):
    import json
    import pandas as pd
    from sklearn.metrics import confusion_matrix
    
    y_true = pd.read_csv(y_true_path.path).values
    y_pred = pd.read_csv(y_pred_path.path).values
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Store confusion matrix for UI visualization
    metrics.log_confusion_matrix(
        categories=["cat", "dog", "bird"],
        matrix=cm.tolist()
    )
```

> **Pattern 5: HTML/Markdown (Rich Outputs)**

```python
@dsl.component
def generate_report(
    analysis_results: Input[Dataset],
    report: Output[HTML]            # Renders inline in KFP UI
):
    import base64
    
    html_content = """
    <html>
      <body>
        <h1>Training Report</h1>
        <div style="color: green;">Model trained successfully!</div>
      </body>
    </html>
    """
    
    # Write HTML to artifact path
    with open(report.path, 'w') as f:
        f.write(html_content)
    
    # UI will display this HTML inline in the "Artifacts" tab
```


## Example 1: Hello World Pipeline

### Complete Code

```python
from kfp import dsl, compiler, Client

# Step 1: Define Component
@dsl.component
def say_hello(name: str) -> str:
    hello_text = f"Hello, {name}!"
    print(hello_text)  # Logs to Kubeflow UI
    return hello_text

# Step 2: Define Pipeline
@dsl.pipeline
def hello_pipeline(recipient: str) -> str:
    hello_task = say_hello(name=recipient)
    return hello_task.output

# Step 3: Compile
compiler.Compiler().compile(hello_pipeline, "pipeline.yaml")

# Step 4: Run
client = Client(host="http://localhost:8080")
run = client.create_run_from_pipeline_package(
    "pipeline.yaml",
    arguments={"recipient": "World"}
)
```

### Breakdown

#### Component Definition

```python
@dsl.component
def say_hello(name: str) -> str:
```
- **Input**: `name` (string parameter)
- **Output**: Returns string
- **Print statements**: Appear in Kubeflow logs

#### Pipeline Definition

```python
@dsl.pipeline
def hello_pipeline(recipient: str) -> str:
    hello_task = say_hello(name=recipient)
    return hello_task.output
```
- **Task**: `hello_task` is an instance of the component
- **Accessing output**: `hello_task.output` passes data between steps

#### Compilation

```python
compiler.Compiler().compile(hello_pipeline, "pipeline.yaml")
```
- Generates YAML workflow definition
- Required before execution

#### Execution

```python
client = Client(host="http://localhost:8080")
run = client.create_run_from_pipeline_package(
    "pipeline.yaml",
    arguments={"recipient": "World"}
)
```
- Connects to Kubeflow Pipelines API
- Triggers pipeline run

---

## Example 2: ML Training Pipeline {#example-2}

### Architecture Overview
```
generate_data -> train_model -> evaluate_model -> output_result
     |              |              |
  [CSV File]   [Model File]   [Metrics]
```

### Component 1: Data Generation

```python
@dsl.component(
    base_image=BASE_IMAGE, 
    packages_to_install=["pandas", "scikit-learn"]
)
def generate_data(
    train_data: Output[Artifact], 
    test_data: Output[Artifact]
):
    import pandas as pd
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    # Create synthetic dataset
    X, y = make_classification(n_samples=500, n_features=5, random_state=42)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["target"] = y

    # Split dataset
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # Save to artifact paths (mounted by KFP)
    train_df.to_csv(train_data.path, index=False)
    test_df.to_csv(test_data.path, index=False)
```

**Key Points:**
- `Output[Artifact]`: Declares output file artifacts
- `train_data.path`: Automatically generated path in container
- Must save files to these paths for next steps to access

### Component 2: Model Training

```python
@dsl.component(
    base_image=BASE_IMAGE, 
    packages_to_install=["pandas", "scikit-learn", "joblib"]
)
def train_model(
    train_data: Input[Artifact], 
    model: Output[Model]
):
    import pandas as pd
    import joblib
    from sklearn.linear_model import LogisticRegression

    # Read data from previous step
    df = pd.read_csv(train_data.path)
    X = df.drop("target", axis=1)
    y = df["target"]

    # Train
    clf = LogisticRegression()
    clf.fit(X, y)

    # Save model to output path
    joblib.dump(clf, model.path)
```

**Key Points:**
- `Input[Artifact]`: Receives file from previous step
- `Output[Model]`: Specialized artifact type for models
- Read from input path, write to output path

### Component 3: Model Evaluation

```python
@dsl.component(
    base_image=BASE_IMAGE, 
    packages_to_install=["pandas", "scikit-learn", "joblib"]
)
def evaluate_model(
    test_data: Input[Artifact],
    model: Input[Model],
    metrics: Output[Metrics],
) -> float:
    import pandas as pd
    import joblib
    from sklearn.metrics import accuracy_score, precision_score, recall_score

    # Load data and model
    df = pd.read_csv(test_data.path)
    clf = joblib.load(model.path)

    X = df.drop("target", axis=1)
    y = df["target"]
    preds = clf.predict(X)

    # Calculate metrics
    acc = accuracy_score(y, preds)
    precision = precision_score(y, preds)
    recall = recall_score(y, preds)

    # Log to Kubeflow Metrics UI (visible in dashboard)
    metrics.log_metric("accuracy", acc)
    metrics.log_metric("precision", precision)
    metrics.log_metric("recall", recall)

    return acc
```

**Key Points:**

- `Output[Metrics]`: Special artifact for key-value metrics
- `metrics.log_metric()`: Displays values in Kubeflow UI
- Can return both artifacts AND primitive values

### Component 4: Output Result
```python
@dsl.component(base_image=BASE_IMAGE)
def output_result(acc: float) -> str:
    result = f"Model accuracy: {acc}"
    print(result)
    return result
```

### Pipeline Definition

```python
@dsl.pipeline(name="ml-training-pipeline-v2")
def ml_pipeline():
    # Step 1: Data generation
    data = generate_data()

    # Step 2: Training (consumes train_data)
    # Access named outputs using dictionary syntax
    model_task = train_model(train_data=data.outputs["train_data"])

    # Step 3: Evaluation (consumes test_data and model)
    eval_task = evaluate_model(
        test_data=data.outputs["test_data"],
        model=model_task.outputs["model"],
    )

    # Step 4: Output (consumes accuracy float)
    # For return values, use "Output" as the key
    output_result(acc=eval_task.outputs["Output"])
```

**Key Points:**
- Named outputs: `data.outputs["train_data"]`
- Default output name for returns: `"Output"`
- Pipeline builds execution graph automatically

### Execution

```python
if __name__ == "__main__":
    # Compile to YAML
    compiler.Compiler().compile(
        pipeline_func=ml_pipeline, 
        package_path="ml_pipeline.yaml"
    )

    # Connect to Kubeflow
    client = Client(host="http://localhost:8080")

    # Run pipeline
    run = client.create_run_from_pipeline_package(
        pipeline_file="ml_pipeline.yaml",
        experiment_name="ml-experiment",
        run_name="ml-run-v2",
    )

    print(f"Run ID: {run.run_id}")
```


## 🧹 Clean up failed runs

After fixing, delete old broken ones:

```bash
kubectl delete workflows -n kubeflow --all
```
Or only failed pods:

```bash
kubectl delete pod -n kubeflow -l workflows.argoproj.io/workflow
```

## Troubleshoot

Once again, the main thing to remember is that the component is executed within the context of a Kubernetes Pod. Why is this important? Each Pod would have a predefined memory limit. If this memory limit is exceeded, for example, if processing a large amount of data takes too much RAM, then the Pod would be killed with the dreaded `OOMKilled` error.

