from kfp import dsl
from kfp.dsl import Output, Input, Artifact, Model, Metrics

BASE_IMAGE = "python:3.11-slim"


# 1️⃣ Generate dataset
@dsl.component(base_image=BASE_IMAGE, packages_to_install=["pandas", "scikit-learn"])
def generate_data(train_data: Output[Artifact], test_data: Output[Artifact]):
    import pandas as pd
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    # Create dataset
    X, y = make_classification(n_samples=500, n_features=5, random_state=42)

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["target"] = y

    # ✅ Split (IMPORTANT)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    train_df.to_csv(train_data.path, index=False)
    test_df.to_csv(test_data.path, index=False)


# 2️⃣ Train model
@dsl.component(
    base_image=BASE_IMAGE, packages_to_install=["pandas", "scikit-learn", "joblib"]
)
def train_model(train_data: Input[Artifact], model: Output[Model]):
    import pandas as pd
    import joblib
    from sklearn.linear_model import LogisticRegression

    df = pd.read_csv(train_data.path)

    X = df.drop("target", axis=1)
    y = df["target"]

    clf = LogisticRegression()
    clf.fit(X, y)

    joblib.dump(clf, model.path)


# 3️⃣ Evaluate model (with named outputs)
@dsl.component(
    base_image=BASE_IMAGE, packages_to_install=["pandas", "scikit-learn", "joblib"]
)
def evaluate_model(
    test_data: Input[Artifact],
    model: Input[Model],
    metrics: Output[Metrics],
) -> float:
    import pandas as pd
    import joblib
    from sklearn.metrics import accuracy_score, precision_score, recall_score

    df = pd.read_csv(test_data.path)

    X = df.drop("target", axis=1)
    y = df["target"]

    clf = joblib.load(model.path)
    preds = clf.predict(X)

    acc = accuracy_score(y, preds)
    precision = precision_score(y, preds)
    recall = recall_score(y, preds)

    # ✅ Log multiple metrics (visible in Kubeflow UI)
    metrics.log_metric("accuracy", acc)
    metrics.log_metric("precision", precision)
    metrics.log_metric("recall", recall)

    return acc


# 4️⃣ Output result
@dsl.component(base_image=BASE_IMAGE)
def output_result(acc: float) -> str:
    result = f"Model accuracy: {acc}"
    print(result)
    return result


# 🔁 Pipeline
@dsl.pipeline(name="ml-training-pipeline-v2")
def ml_pipeline():
    # Step 1
    data = generate_data()

    # Step 2
    model_task = train_model(train_data=data.outputs["train_data"])

    # Step 3
    eval_task = evaluate_model(
        test_data=data.outputs["test_data"],
        model=model_task.outputs["model"],
    )

    # Step 4
    output_result(acc=eval_task.outputs["Output"])


# 🚀 Compile & Run
if __name__ == "__main__":
    from kfp import compiler, Client

    # Compile pipeline
    compiler.Compiler().compile(
        pipeline_func=ml_pipeline, package_path="ml_pipeline.yaml"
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
