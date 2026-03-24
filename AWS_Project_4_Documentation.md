# AWS SageMaker Image Classification Project
## Production-Grade ML Deployment on AWS

**Student Name:** Gourav Karwasara
**Project:** Amazon Web Services Part 2 - Project 4  
**Date:** January 29, 2026

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Step 1: Training and Deployment on SageMaker](#step-1-training-and-deployment-on-sagemaker)
3. [Step 2: EC2 Training](#step-2-ec2-training)
4. [Step 3: Lambda Function Setup](#step-3-lambda-function-setup)
5. [Step 4: Security and Testing](#step-4-security-and-testing)
6. [Step 5: Concurrency and Auto-Scaling](#step-5-concurrency-and-auto-scaling)
7. [Project Files Reference](#project-files-reference)
8. [Conclusion](#conclusion)

---

## Project Overview

This project focuses on transforming an existing image classification machine learning project into a production-grade deployment on AWS. The goal is to apply core MLOps principles using AWS services to ensure the model is ready for real business use.

### Key Objectives:
- Train and deploy an image classification model on AWS SageMaker
- Implement training on EC2 instances
- Create a Lambda function for serverless inference
- Configure security policies and test the deployment
- Implement concurrency and auto-scaling for production readiness

### Technology Stack:
- **AWS SageMaker** - Managed ML training and deployment
- **AWS EC2** - Self-managed compute instances
- **AWS Lambda** - Serverless inference layer
- **AWS S3** - Data storage
- **PyTorch** - Deep learning framework
- **ResNet-50** - Pre-trained model architecture

---

## Step 1: Training and Deployment on SageMaker

### Questions/Requirements:

1. **What type of SageMaker instance should be created?**
   - Create an Amazon SageMaker notebook instance in SageMaker Studio
   - Justify the instance type selection

2. **How to set up S3 bucket for data storage?**
   - Create an S3 bucket for training and validation data
   - Update all references to point to the new bucket

3. **How to train and deploy the model?**
   - Run the provided notebook to train the model
   - Deploy the trained model as a SageMaker endpoint

4. **How to enable multi-instance training?**
   - Modify the estimator configuration to use multiple training instances

### Implementation:

#### 1.1 SageMaker Instance Setup

**Instance Type Selected:** ml.t3.medium

**Instance Specifications:**
- **Type:** ml.t3.medium
- **Storage:** 5 GB
- **RAM:** 4 GiB

**Justification:**
- Balanced compute and memory for notebook operations
- Cost-effective for development and experimentation
- Sufficient resources for managing training jobs and deployments
- Appropriate for running Jupyter notebooks and coordinating SageMaker training
- Training jobs use separate GPU instances, so notebook instance doesn't need GPU

**Screenshot:**
![SageMaker Notebook Instance](project/jupyter_notebook.png)

---

#### 1.2 S3 Bucket Configuration

An Amazon S3 bucket was created **programmatically** from the SageMaker notebook to store training and validation data:

**Why S3?**
- Scalable and durable storage
- Cost-effective for large datasets
- Seamless integration with SageMaker training jobs

**Configuration Steps:**
1. S3 bucket created programmatically using SageMaker session in the notebook
2. Updated bucket references in cells 3, 8, and 16 of the notebook (if needed)
3. Executed first three cells to download dataset locally
4. Uploaded dataset to the configured S3 bucket automatically

**Screenshot:**
![S3 Bucket](project/s3_bucket.png)

---

#### 1.3 Model Training and Deployment

**Training Process:**
- Used SageMaker estimator with GPU-enabled instances
- Training job status monitored through **Training > Training Jobs** section
- Training script: `hpo.py` (hyperparameter optimization)

**Model Architecture:**
- Base model: ResNet-50 (pre-trained)
- Modified final layer for 133 dog breed classes
- Custom fully connected layers for classification

**Deployment:**
- Model deployed as SageMaker endpoint for real-time inference
- Endpoint visible in **Inference > Endpoints** section
- Endpoint configured for low-latency inference

**Screenshot:**
![Deployed Endpoint](project/endpoint_published.png)

---

#### 1.4 Multi-Instance Training

To enable distributed training, the estimator configuration was modified:

**Configuration:**
```python
# Increased number of training instances for distributed workload
instance_count = 2  # or more for larger datasets
```

**Benefits:**
- Training workload distributed across multiple machines
- Improved training performance
- Demonstrates scalable training capabilities
- Key requirement for production-grade ML pipelines

**Code Reference:** See `hpo.py` - SageMaker training script with hyperparameter tuning

---

## Step 2: EC2 Training

### Questions/Requirements:

1. **What EC2 instance type should be selected for training?**
   - Select appropriate instance based on performance and cost
   - Justify the instance type choice

2. **How to set up the EC2 environment?**
   - Download and extract the dataset
   - Prepare directory structure for model storage

3. **How to train the model on EC2?**
   - Create training script
   - Execute training and save model

4. **What are the differences between EC2 and SageMaker training?**
   - Identify key differences in code and workflow

### Implementation:

#### 2.1 EC2 Instance Setup

**Instance Type Selected:** `g4dn.xlarge`

**AMI Selected:** Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.9 (Amazon Linux 2023)

**Justification:**
- **GPU Acceleration:** g4dn.xlarge provides NVIDIA T4 GPU for deep learning
- **Cost-Efficient:** Balanced performance-to-cost ratio for this workload
- **Pre-configured Environment:** Deep Learning AMI includes:
  - GPU drivers (NVIDIA)
  - CUDA toolkit
  - PyTorch framework
  - Common ML libraries
- **Faster Setup:** No driver/CUDA compatibility issues
- **Production-Ready:** Suitable for real-world ML workloads

**Connection:**
```bash
ssh -i <key-pair>.pem ec2-user@<instance-ip>
```

**Screenshot:**
![EC2 Lab Space](project/lab_space.png)

---

#### 2.2 Dataset Preparation

**Download and Extract Dataset:**
```bash
wget https://s3-us-west-1.amazonaws.com/udacity-aind/dog-project/dogImages.zip
unzip dogImages.zip
```

**Create Model Storage Directory:**
```bash
mkdir TrainedModels
```

**Create Training Script:**
```bash
vim solution.py
# Pasted content from ec2train1.py
```

---

#### 2.3 Model Training on EC2

**Execute Training:**
```bash
python solution.py
```

**Training Process:**
- Uses ResNet-50 architecture
- Trains for 5 epochs with early stopping
- Saves model to `TrainedModels/model.pth`
- No SageMaker dependencies required

**Screenshot:**
![EC2 Training Output](project/ec2_output.png)

**Code Reference:** See `ec2train1.py` - Standalone training script for EC2

---

#### 2.4 Key Differences: EC2 vs SageMaker

| Aspect | SageMaker | EC2 |
|--------|-----------|-----|
| **Environment** | Managed service | Self-managed infrastructure |
| **Training API** | Uses estimators, training jobs | Direct Python execution |
| **Model Storage** | Automatic S3 upload | Manual local filesystem |
| **Deployment** | Built-in endpoint deployment | Manual deployment required |
| **Dependencies** | SageMaker SDK required | Standalone Python script |
| **Abstraction** | High-level, simplified | Low-level, full control |
| **Setup Complexity** | Minimal | Requires environment configuration |
| **Cost Model** | Pay per training job | Pay per instance hour |
| **Flexibility** | Limited customization | Complete control |

**Key Takeaway:** SageMaker abstracts infrastructure and deployment, while EC2 provides full control but requires more manual setup.

---

## Step 3: Lambda Function Setup

### Questions/Requirements:

1. **How to create a Lambda function for inference?**
   - Set up Lambda function with Python 3 runtime
   - Use provided starter code

2. **How to connect Lambda to SageMaker endpoint?**
   - Update endpoint name in Lambda code
   - Configure proper invocation

3. **How should the Lambda response be structured?**
   - Follow API best practices for return statements

### Implementation:

#### 3.1 Lambda Function Creation

**Runtime:** Python 3

**Purpose:** Lightweight inference layer for API integration

**Configuration:**
- Function name: dog-classifier-lambda
- Runtime: Python 3.10
- Timeout: 30 seconds (to handle endpoint latency)
- Memory: 512 MB

**Endpoint Configuration:**
```python
ENDPOINT_NAME = "pytorch-inference-2026-01-29-15-29-23-075"
```

**Screenshot:**
![Lambda Version Published](project/lambda_version_published.png)

---

#### 3.2 Lambda Function Implementation

The Lambda function serves as an API layer between external requests and the SageMaker endpoint.

**Key Features:**
1. **Input Processing:** Accepts image URL from event payload
2. **Endpoint Invocation:** Uses boto3 to call SageMaker endpoint
3. **Response Formatting:** Returns API-friendly JSON response

**Workflow:**
```
User Request → Lambda Function → SageMaker Endpoint → Model Prediction → Lambda Response
```

**Response Structure (Best Practices):**
```python
{
    "statusCode": 200,
    "headers": {
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": "*"
    },
    "body": "<prediction_result>"
}
```

**Components:**
- ✅ Status code (200 for success)
- ✅ Headers with content type
- ✅ CORS headers for cross-origin requests
- ✅ Result type indicator
- ✅ Serialized response body

**Code Reference:** See `lamdafunction.py` - Lambda handler implementation

---

## Step 4: Security and Testing

### Questions/Requirements:

1. **What IAM policies are needed for Lambda?**
   - Configure IAM role for Lambda execution
   - Attach appropriate SageMaker permissions

2. **How to test the Lambda function?**
   - Use AWS Lambda test feature
   - Verify endpoint invocation

3. **What security concerns exist in the project?**
   - Identify potential IAM vulnerabilities
   - Suggest improvements for production

### Implementation:

#### 4.1 Lambda IAM Security Configuration

**IAM Role Setup:**
- Identified Lambda execution role
- Attached `SageMakerFullAccess` policy

**Policy Purpose:**
- Allows Lambda to invoke SageMaker endpoints
- Grants access to `invoke_endpoint()` API

**Production Consideration:**
While `SageMakerFullAccess` is sufficient for this project, production environments should use **least-privilege policies** with limited permissions.

**Screenshots:**
![Lambda Role with SageMaker Full Access](project/lambda_role_full_sagemaker.png)
![Lambda Role Custom Policy](project/lambda_role_custom.png)

---

#### 4.2 Lambda Function Testing

**Test Configuration:**
- Used AWS Lambda console test feature
- Test event with publicly accessible image URL
- Test image: `lab.jpg`

**Test Event:**
```json
{
  "url": "https://s3.amazonaws.com/cdn-origin-etr.akc.org/wp-content/uploads/2017/11/20113314/labrador-retriever-dog-breed-guide.jpg"
}
```

**Test Results:**
- ✅ Lambda successfully invoked SageMaker endpoint
- ✅ Received prediction with 133 confidence scores
- ✅ Response properly formatted as JSON

**Screenshot:**
![Lambda Test Output](project/lambda_output.png)

**Full Response:** See `lambda_response.json` - Complete prediction output

**Prediction Output (Sample):**
- Returns array of 133 numerical values
- Each value represents model confidence for one dog breed class
- Highest value indicates predicted breed

---

#### 4.3 Security Considerations and Vulnerabilities

**Identified Security Concerns:**

1. **Overly Permissive IAM Policies**
   - Issue: Using `SageMakerFullAccess` grants broad permissions
   - Risk: Potential access to unintended resources
   - Fix: Create custom policy with specific permissions:
     ```json
     {
       "Effect": "Allow",
       "Action": "sagemaker:InvokeEndpoint",
       "Resource": "arn:aws:sagemaker:region:account:endpoint/specific-endpoint-name"
     }
     ```

2. **Unused IAM Roles**
   - Issue: Old roles from past experiments remain active
   - Risk: Increased attack surface
   - Fix: Regular IAM audits and removal of inactive roles

3. **Missing Resource-Level Permissions**
   - Issue: Policies not scoped to specific resources
   - Risk: Could allow access to other endpoints or services
   - Fix: Use resource ARNs in policy statements

4. **No MFA on Root Account**
   - Issue: Critical for production environments
   - Fix: Enable MFA for all privileged accounts

5. **Missing CloudWatch Logging**
   - Issue: Limited visibility into function invocations
   - Fix: Enable detailed CloudWatch logging for audit trails

**Production Best Practices:**
- Implement least-privilege access
- Regular security audits
- Enable AWS CloudTrail for compliance
- Use AWS Secrets Manager for sensitive data
- Implement VPC endpoints for private communication

---

## Step 5: Concurrency and Auto-Scaling

### Questions/Requirements:

1. **How to configure Lambda concurrency?**
   - Set up provisioned concurrency
   - Justify configuration choices

2. **How to enable SageMaker endpoint auto-scaling?**
   - Configure auto-scaling policy
   - Define scaling metrics and thresholds

3. **What is the rationale for these configurations?**
   - Explain traffic, cost, and efficiency considerations

### Implementation:

#### 5.1 Lambda Provisioned Concurrency

**Configuration:**
- **Provisioned Concurrency:** 10 concurrent executions
- **Version:** Published Lambda version (required for provisioned concurrency)

**Purpose:**
- Eliminates cold-start latency
- Ensures 10 Lambda instances are always warm and ready
- Provides predictable, low-latency responses

**Benefits:**
1. **Consistent Performance:** No initialization delay
2. **Improved User Experience:** Faster response times
3. **Traffic Spike Handling:** Ready for burst traffic
4. **Production-Ready:** Suitable for user-facing applications

**Cost Consideration:**
- Provisioned concurrency has hourly cost
- Balances performance needs with budget
- 10 instances appropriate for moderate traffic

**Screenshot:**
![Lambda Version Published for Concurrency](project/lambda_version_published.png)

---

#### 5.2 SageMaker Endpoint Auto-Scaling

**Auto-Scaling Configuration:**

| Parameter | Value |
|-----------|-------|
| **Scaling Metric** | CPUUtilization |
| **Target Value** | 50% |
| **Instance Count Range** | 1-5 instances |
| **Scale Out Cooldown** | 600 seconds (10 minutes) |
| **Scale In Cooldown** | 600 seconds (10 minutes) |

**How It Works:**
1. **Scale Out:** When CPU > 50%, add instances (up to 5 max)
2. **Scale In:** When CPU < 50%, remove instances (down to 1 min)
3. **Cooldown:** Wait 10 minutes between scaling actions

**Scaling Behavior:**
```
Low Traffic (CPU < 50%)  → 1 instance  → Cost optimization
Medium Traffic (CPU ≈ 50%) → 2-3 instances → Balanced
High Traffic (CPU > 50%)  → 4-5 instances → Maximum performance
```

**Screenshot:**
![Endpoint Auto-Scaling Configuration](project/endpoint_autoscaling.png)

---

#### 5.3 Configuration Rationale

**Why CPUUtilization at 50%?**
- ✅ Balanced threshold for scaling decisions
- ✅ Prevents over-provisioning (wastes money)
- ✅ Prevents under-provisioning (degrades performance)
- ✅ Allows headroom for traffic spikes

**Why 600-second Cooldown?**
- ✅ Prevents rapid scaling oscillations
- ✅ Allows time for metrics to stabilize
- ✅ Reduces unnecessary instance launches/terminations
- ✅ Cost-effective for workloads with variable traffic

**Why 1-5 Instance Range?**
- **Minimum (1):** Cost-efficient during low traffic
- **Maximum (5):** Caps costs while handling peak load
- **Range:** Provides flexibility for varying demand

**Traffic & Cost Considerations:**

| Scenario | Instances | Behavior | Cost Impact |
|----------|-----------|----------|-------------|
| **Low Traffic** | 1 | Minimal cost, adequate performance | Low |
| **Moderate Traffic** | 2-3 | Auto-scales as needed | Medium |
| **High Traffic** | 4-5 | Maintains low latency | High |
| **Burst Traffic** | Scales up to 5 | Handles spikes, then scales down | Variable |

**Production Benefits:**
1. **Cost Efficiency:** Only pay for needed capacity
2. **Performance:** Maintains low latency under load
3. **Reliability:** Handles unpredictable traffic patterns
4. **Automation:** No manual intervention required

---

## Project Files Reference

### Python Scripts

1. **hpo.py**
   - SageMaker training script with hyperparameter optimization
   - Uses argparse for configuration
   - Includes train/test/validation functions
   - Saves model to SageMaker model directory

2. **ec2train1.py**
   - Standalone training script for EC2
   - No SageMaker dependencies
   - Saves model locally to `TrainedModels/`
   - Configurable batch size and learning rate

3. **infernce2.py**
   - SageMaker inference script
   - Implements `model_fn`, `input_fn`, `predict_fn`
   - Handles both JPEG and JSON inputs
   - Loads trained ResNet-50 model

4. **lamdafunction.py**
   - AWS Lambda handler
   - Invokes SageMaker endpoint via boto3
   - Returns formatted API response
   - Handles URL-based image input

### Configuration Files

1. **lambda_response.json**
   - Sample Lambda test response
   - Contains 133 confidence scores for dog breeds
   - Demonstrates successful endpoint invocation

### Jupyter Notebook

1. **train_and_deploy-solution.ipynb**
   - Complete workflow for SageMaker training and deployment
   - Includes S3 setup, estimator configuration, and endpoint deployment
   - Multi-instance training configuration

### Screenshots

1. **jupyter_notebook.png** - SageMaker notebook instance
2. **s3_bucket.png** - S3 bucket with training data
3. **endpoint_published.png** - Deployed SageMaker endpoint
4. **lab_space.png** - EC2 instance workspace
5. **ec2_output.png** - Training output on EC2
6. **lambda_version_published.png** - Lambda function with provisioned concurrency
7. **lambda_output.png** - Lambda test results
8. **lambda_role_full_sagemaker.png** - IAM role with SageMaker access
9. **lambda_role_custom.png** - Custom IAM policy configuration
10. **endpoint_autoscaling.png** - Auto-scaling configuration
11. **lab.jpg** - Test image for inference

---

## Additional Configuration Details

### EC2 Instance Specifications

- **Instance Type:** g4dn.xlarge
- **GPU:** NVIDIA T4 Tensor Core
- **vCPUs:** 4
- **Memory:** 16 GB
- **GPU Memory:** 16 GB
- **AMI:** Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.9 (Amazon Linux 2023)

### Auto-Scaling Configuration Summary

- **Scale In Cooldown:** 600 seconds
- **Scale Out Cooldown:** 600 seconds
- **Instance Count Range:** 1-5
- **Target Metric:** CPUUtilization
- **Target Value:** 50%

### Lambda Configuration Summary

- **Runtime:** Python 3.10
- **Timeout:** 30 seconds
- **Memory:** 512 MB
- **Provisioned Concurrency:** 10
- **IAM Policy:** SageMakerFullAccess

---

## Conclusion

This project successfully demonstrates the implementation of a production-grade ML deployment on AWS. Key achievements include:

✅ **SageMaker Training & Deployment**
- GPU-enabled training with multi-instance support
- Real-time inference endpoint deployment
- Integration with S3 for data management

✅ **EC2 Training**
- Standalone training environment
- Cost-effective alternative to managed services
- Full control over infrastructure

✅ **Serverless Inference**
- Lambda function for API integration
- Proper IAM security configuration
- API-compliant response formatting

✅ **Security & Testing**
- IAM policy implementation
- Successful endpoint testing
- Vulnerability identification and mitigation strategies

✅ **Production Readiness**
- Lambda provisioned concurrency for consistent performance
- Endpoint auto-scaling for cost efficiency
- Scalable architecture for varying traffic patterns

### MLOps Best Practices Implemented:

1. **Scalability:** Auto-scaling and multi-instance training
2. **Cost Optimization:** Dynamic scaling based on demand
3. **Security:** Least-privilege IAM policies (recommended)
4. **Reliability:** Provisioned concurrency eliminates cold starts
5. **Monitoring:** CloudWatch integration for logging and metrics
6. **Flexibility:** Support for both SageMaker and EC2 training

### Real-World Production Considerations:

This deployment is ready for real-world applications with the following characteristics:
- **High throughput** through concurrent Lambda executions
- **Low latency** via provisioned concurrency and endpoint auto-scaling
- **Cost efficiency** through dynamic scaling
- **Security** via IAM policies and VPC integration
- **Auditability** through CloudWatch logs and metrics

The project demonstrates the ability to design, implement, and optimize advanced ML pipelines at scale, suitable for enterprise production environments.

---

**Project Completed:** January 29, 2026  
**AWS Services Used:** SageMaker, EC2, Lambda, S3, IAM, CloudWatch
