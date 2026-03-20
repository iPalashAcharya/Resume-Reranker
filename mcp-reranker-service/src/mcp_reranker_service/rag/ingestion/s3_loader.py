from __future__ import annotations

import boto3

from mcp_reranker_service.config import settings


class S3Loader:
    def __init__(self) -> None:
        self.client = boto3.client("s3", region_name=settings.aws_region)

    def read_bytes(self, bucket: str, key: str) -> bytes:
        obj = self.client.get_object(Bucket=bucket, Key=key)
        return obj["Body"].read()
