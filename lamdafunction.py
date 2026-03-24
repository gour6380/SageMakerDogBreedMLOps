import json
import boto3

runtime = boto3.client("sagemaker-runtime")

ENDPOINT_NAME = "pytorch-inference-2026-01-29-15-29-23-075"
JSON_CONTENT_TYPE = "application/json"

def _get_url(event: dict) -> str:
    # Direct Lambda test: { "url": "..." }
    if isinstance(event, dict) and "url" in event and event["url"]:
        return event["url"]

    # API Gateway style: { "body": "{\"url\": \"...\"}" } or { "body": {"url": "..."} }
    if isinstance(event, dict) and "body" in event:
        body = event["body"]
        if isinstance(body, str):
            body = json.loads(body)
        if isinstance(body, dict) and "url" in body and body["url"]:
            return body["url"]

    raise KeyError("Expected 'url' either at top-level or inside 'body'.")

def lambda_handler(event, context):
    url = _get_url(event)

    payload = {"url": url}

    resp = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType=JSON_CONTENT_TYPE,
        Accept=JSON_CONTENT_TYPE,
        Body=json.dumps(payload),
    )

    # Endpoint returns raw bytes; decode to string (likely JSON-serializable tensor/array)
    result = resp["Body"].read().decode("utf-8")

    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
        "body": result,
    }