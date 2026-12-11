"""
PropVal Analytics — SageMaker Serverless Endpoint Deploy, Invoke & Teardown Helper
==================================================================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)

Usage:
    # Deploy serverless endpoint from a SageMaker training job or local model.tar.gz:
    python aws/sagemaker_deploy_and_test.py deploy --role-arn <SAGEMAKER_ROLE_ARN>

    # Invoke live endpoint with a sample 8-feature payload:
    python aws/sagemaker_deploy_and_test.py invoke --endpoint-name propval-serverless-endpoint

    # Delete endpoint & endpoint config after verification (Free Tier hygiene):
    python aws/sagemaker_deploy_and_test.py teardown --endpoint-name propval-serverless-endpoint
"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
import tempfile
from pathlib import Path

import boto3

SAMPLE_RECORD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.98412698,
    "AveBedrms": 1.02380952,
    "Population": 322.0,
    "AveOccup": 2.55555556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def package_model_tarball(model_path: Path, script_path: Path, out_tar: Path) -> Path:
    """Create model.tar.gz containing model.joblib and inference script code/."""
    with tarfile.open(out_tar, "w:gz") as tar:
        tar.add(model_path, arcname="model.joblib")
        tar.add(script_path, arcname="code/inference.py")
    return out_tar


def deploy_serverless(
    role_arn: str,
    endpoint_name: str,
    region: str,
    memory_mb: int,
    max_concurrency: int,
    bucket_name: str | None,
) -> None:
    import sagemaker
    from sagemaker.serverless import ServerlessInferenceConfig
    from sagemaker.sklearn.model import SKLearnModel

    boto_sess = boto3.Session(region_name=region)
    sm_sess = sagemaker.Session(boto_session=boto_sess, default_bucket=bucket_name)
    bucket = sm_sess.default_bucket()

    model_path = Path("artifacts/champion/model.joblib")
    script_path = Path("aws/sagemaker_train.py")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing '{model_path}'. Train or promote a champion model first."
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = package_model_tarball(
            model_path=model_path,
            script_path=script_path,
            out_tar=Path(tmpdir) / "model.tar.gz",
        )
        s3_uri = sm_sess.upload_data(
            path=str(tar_path),
            bucket=bucket,
            key_prefix="propval-a03/model",
        )

    print(f"Uploaded SageMaker model tarball to: {s3_uri}")

    sk_model = SKLearnModel(
        model_data=s3_uri,
        role=role_arn,
        entry_point="sagemaker_train.py",
        source_dir="aws",
        framework_version="1.2-1",
        py_version="py3",
        sagemaker_session=sm_sess,
    )

    serverless_cfg = ServerlessInferenceConfig(
        memory_size_in_mb=memory_mb,
        max_concurrency=max_concurrency,
    )
    print(
        f"Deploying SageMaker Serverless Endpoint '{endpoint_name}' "
        f"(memory={memory_mb}MB, max_concurrency={max_concurrency})..."
    )
    sk_model.deploy(
        endpoint_name=endpoint_name,
        serverless_inference_config=serverless_cfg,
    )
    print(f"Endpoint '{endpoint_name}' is InService in region '{region}'.")


def invoke_endpoint(endpoint_name: str, region: str) -> None:
    runtime = boto3.client("sagemaker-runtime", region_name=region)
    payload = json.dumps({"instances": [SAMPLE_RECORD]})
    resp = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=payload.encode("utf-8"),
    )
    body = json.loads(resp["Body"].read().decode("utf-8"))
    print(f"SageMaker Endpoint '{endpoint_name}' response:")
    print(json.dumps(body, indent=2))


def teardown_endpoint(endpoint_name: str, region: str) -> None:
    sm_client = boto3.client("sagemaker", region_name=region)
    try:
        desc = sm_client.describe_endpoint(EndpointName=endpoint_name)
        config_name = desc["EndpointConfigName"]
        sm_client.delete_endpoint(EndpointName=endpoint_name)
        print(f"Deleted SageMaker endpoint: {endpoint_name}")
        sm_client.delete_endpoint_config(EndpointConfigName=config_name)
        print(f"Deleted SageMaker endpoint config: {config_name}")
    except sm_client.exceptions.ClientError as exc:
        print(f"Teardown notice: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SageMaker Serverless helper.")
    parser.add_argument("action", choices=["deploy", "invoke", "teardown"])
    parser.add_argument(
        "--endpoint-name",
        default=os.getenv("SAGEMAKER_ENDPOINT_NAME", "propval-serverless-endpoint"),
    )
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    parser.add_argument("--role-arn", default=os.getenv("SAGEMAKER_ROLE_ARN", ""))
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--memory-mb", type=int, default=1024, choices=[1024, 2048])
    parser.add_argument("--max-concurrency", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.action == "deploy":
        if not args.role_arn:
            raise SystemExit("--role-arn (or SAGEMAKER_ROLE_ARN) is required for deploy.")
        deploy_serverless(
            role_arn=args.role_arn,
            endpoint_name=args.endpoint_name,
            region=args.region,
            memory_mb=args.memory_mb,
            max_concurrency=args.max_concurrency,
            bucket_name=args.bucket,
        )
    elif args.action == "invoke":
        invoke_endpoint(endpoint_name=args.endpoint_name, region=args.region)
    elif args.action == "teardown":
        teardown_endpoint(endpoint_name=args.endpoint_name, region=args.region)
