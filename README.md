# SageMakerDogBreedMLOps

> Production-focused AWS MLOps case study for dog breed image classification using SageMaker training and deployment, EC2-based training, Lambda inference, IAM review, and scaling controls.

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](#)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](#)
[![AWS](https://img.shields.io/badge/Platform-AWS-yellow.svg)](#)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)](#)

## Overview

This repository documents an end-to-end AWS machine learning deployment workflow for a dog breed image classifier. The project starts with SageMaker-managed hyperparameter tuning and multi-instance training, extends to a standalone EC2 training path, and finishes with a SageMaker real-time endpoint invoked through AWS Lambda.

The emphasis is operational readiness rather than notebook-only experimentation. The implementation covers infrastructure choices, deployment mechanics, IAM considerations, Lambda testing, provisioned concurrency, and SageMaker endpoint auto-scaling. The result is a portfolio-ready example of how a computer vision model can be moved from training into a production-style AWS inference pipeline.

## Key Highlights

- **SageMaker training workflow**: `train_and_deploy-solution.ipynb` orchestrates dataset staging, hyperparameter tuning, training, deployment, and endpoint testing.
- **Transfer learning with ResNet-50**: `hpo.py` and `ec2train1.py` adapt a pre-trained ResNet-50 for 133 dog breed classes.
- **Distributed training configuration**: the notebook includes a multi-instance SageMaker estimator with `instance_count=2`.
- **Dual inference entry path**: `infernce2.py` supports both raw JPEG bytes and JSON requests containing an image URL.
- **Serverless invocation layer**: `lamdafunction.py` forwards requests to the SageMaker endpoint and returns an API-friendly JSON response.
- **Production-readiness controls**: the documented deployment includes Lambda provisioned concurrency and SageMaker endpoint auto-scaling.

## Problem Statement

Training an image classifier is only one part of a production ML system. Real deployments also need scalable inference, controllable infrastructure, reliable request handling, and security-conscious service integration. This project addresses that gap by showing how a dog breed classifier can be trained, deployed, invoked, and operationalized across core AWS services.

## Architecture

```text
Dog Images Dataset
    -> S3 staging from SageMaker notebook
    -> SageMaker HPO + training (hpo.py)
    -> Multi-instance training on 2 x ml.g4dn.xlarge
    -> SageMaker real-time endpoint (ml.m5.large)
    -> AWS Lambda invocation layer (lamdafunction.py)
    -> JSON response with model scores

Alternative path:
Dog Images Dataset
    -> EC2 g4dn.xlarge
    -> Standalone PyTorch training (ec2train1.py)
    -> Local model artifact in TrainedModels/model.pth
```

## AWS Configuration Snapshot

| Component | Configuration |
|-----------|---------------|
| SageMaker notebook instance | `ml.t3.medium` |
| SageMaker HPO/training instance | `ml.g4dn.xlarge` |
| Multi-instance training | `instance_count=2` |
| SageMaker endpoint instance | `ml.m5.large` |
| EC2 training instance | `g4dn.xlarge` |
| Lambda runtime | Python 3.10 |
| Lambda memory / timeout | 512 MB / 30 seconds |
| Lambda provisioned concurrency | 10 |
| Endpoint auto-scaling | CPUUtilization target 50%, min 1 / max 5 instances, 600s cooldown |

## Results and Evidence

This repository intentionally avoids inventing model accuracy metrics that are not committed in the project artifacts. Instead, it documents the completed operational outcomes that are backed by code, screenshots, and captured responses.

| Outcome | Evidence |
|--------|----------|
| SageMaker notebook instance configured for orchestration | `img/jupyter_notebook.png` |
| Dataset staged in S3 for SageMaker training | `img/s3_bucket.png` |
| Real-time SageMaker endpoint deployed | `img/endpoint_published.png` |
| Standalone EC2 training path documented and executed | `ec2train1.py`, `img/ec2_output.png`, `img/lab_space.png` |
| Lambda invocation returned a successful response | `lamdafunction.py`, `lambda_response.json`, `img/lambda_output.png` |
| Lambda IAM setup reviewed | `img/lambda_role_full_sagemaker.png`, `img/lambda_role_custom.png` |
| Provisioned concurrency and endpoint auto-scaling configured | `img/lambda_version_published.png`, `img/endpoint_autoscaling.png` |

## Repository Contents

The structure below reflects the primary public files in the repository and excludes local-only or ignored instruction/template files.

```text
SageMakerDogBreedMLOps/
├── README.md
├── AWS_Project_4_Documentation.md
├── train_and_deploy-solution.ipynb
├── hpo.py
├── ec2train1.py
├── infernce2.py
├── lamdafunction.py
├── lambda_response.json
├── writeup.pdf
└── img/
    ├── ec2_output.png
    ├── endpoint_autoscaling.png
    ├── endpoint_published.png
    ├── jupyter_notebook.png
    ├── lab.jpg
    ├── lab_space.png
    ├── lambda_output.png
    ├── lambda_role_custom.png
    ├── lambda_role_full_sagemaker.png
    ├── lambda_version_published.png
    └── s3_bucket.png
```

## File Guide

| File / Folder | Purpose |
|---------------|---------|
| `train_and_deploy-solution.ipynb` | SageMaker notebook for data staging, hyperparameter tuning, training, deployment, and endpoint testing |
| `AWS_Project_4_Documentation.md` | Consolidated project documentation covering implementation decisions, AWS configuration, and submission evidence |
| `hpo.py` | SageMaker-compatible PyTorch training script used for HPO and model training |
| `ec2train1.py` | Standalone EC2 training script without SageMaker-specific modules |
| `infernce2.py` | SageMaker inference entry point for loading the model and processing requests |
| `lamdafunction.py` | Lambda handler that invokes the deployed SageMaker endpoint |
| `lambda_response.json` | Captured successful Lambda response payload |
| `writeup.pdf` | Final project writeup artifact |
| `img/` | AWS console screenshots and supporting visuals for the submission |

## Dataset

- **Dataset**: Udacity AIND dog image classification dataset (`dogImages.zip`)
- **Source**: `https://s3-us-west-1.amazonaws.com/udacity-aind/dog-project/dogImages.zip`
- **Classes**: 133 dog breeds
- **Repository status**: the dataset is not stored in this repository

The SageMaker notebook downloads the archive and stages it to S3. The EC2 workflow downloads and extracts the same archive locally before training.

## Implementation Notes

### Model and Training

- Both training scripts use a pre-trained `resnet50` backbone from `torchvision.models`.
- The classifier head is replaced with a small fully connected network ending in 133 outputs.
- `hpo.py` exposes `--learning_rate` and `--batch_size` for SageMaker hyperparameter tuning.
- The HPO notebook config defines `learning_rate` in the range `0.001` to `0.1` and batch size choices of `32`, `64`, `128`, and `256`.

### Inference and Serving

- `infernce2.py` loads `model.pth`, rebuilds the model architecture, and runs inference inside SageMaker.
- The endpoint accepts:
  - `image/jpeg` for raw image bytes
  - `application/json` with a payload containing a `url`
- `lamdafunction.py` expects a `url` either at the top level of the event or inside `body`, then forwards the request to SageMaker.

### Security and Scaling

- The documented Lambda execution role uses `SageMakerFullAccess` for the project workflow.
- The writeup also calls out that this is broader than ideal and recommends least-privilege IAM for production use.
- Lambda provisioned concurrency is documented at 10 concurrent executions.
- SageMaker endpoint auto-scaling is documented with a target CPU utilization of 50% and an instance range of 1 to 5.

## How to Reproduce the Workflow

### 1. Clone the Repository

```bash
git clone https://github.com/gour6380/SageMakerDogBreedMLOps.git
cd SageMakerDogBreedMLOps
```

### 2. Run the SageMaker Workflow

1. Launch an Amazon SageMaker notebook instance.
2. Upload `train_and_deploy-solution.ipynb`, `hpo.py`, and `infernce2.py`.
3. Run the notebook cells to:
   - download and stage the dataset to S3
   - run hyperparameter tuning
   - create the training estimator
   - execute multi-instance training with `instance_count=2`
   - deploy the trained model to a SageMaker endpoint
4. Record the deployed endpoint name for Lambda integration.

### 3. Deploy and Test the Lambda Layer

1. Create a Lambda function using `lamdafunction.py`.
2. Update `ENDPOINT_NAME` in `lamdafunction.py` to the deployed SageMaker endpoint.
3. Test the function with an event like:

```json
{
  "url": "https://s3.amazonaws.com/cdn-origin-etr.akc.org/wp-content/uploads/2017/11/20113314/Carolina-Dog-standing-outdoors.jpg"
}
```

The Lambda handler returns a JSON response containing `statusCode`, `headers`, and a `body` field with the endpoint output.

### 4. Run the EC2 Training Variant

Use the standalone EC2 path when you want to train outside SageMaker-managed jobs.

```bash
wget https://s3-us-west-1.amazonaws.com/udacity-aind/dog-project/dogImages.zip
unzip dogImages.zip
mkdir -p TrainedModels
python ec2train1.py
```

`ec2train1.py` expects the extracted dataset under `dogImages/` and saves the trained weights to `TrainedModels/model.pth`.

## Expected Outputs

- A SageMaker-trained model artifact and deployed inference endpoint
- A working Lambda function that invokes the endpoint and returns JSON output
- A local EC2-trained model checkpoint at `TrainedModels/model.pth`
- Submission screenshots under `img/`
- A sample successful Lambda response in `lambda_response.json`

## Limitations

- The repository does not include the dataset or trained model artifacts.
- The Lambda response returns raw model scores, not mapped dog breed labels.
- Infrastructure is documented through notebook steps and screenshots rather than infrastructure-as-code.
- Some AWS resource names, especially the SageMaker endpoint name, require manual updates before reuse.

## Future Improvements

- Add post-processing to convert model scores into ranked breed predictions.
- Replace broad IAM permissions with a least-privilege policy scoped to a specific endpoint.
- Add infrastructure-as-code for SageMaker, Lambda, IAM, and auto-scaling configuration.
- Add automated validation for endpoint health and Lambda latency.

## Acknowledgements

- Udacity AIND dog image classification project assets
- AWS SageMaker, Lambda, EC2, IAM, and S3 services
- PyTorch and torchvision for model training and inference
