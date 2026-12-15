"""Optional S3 output for the direct JSONL builder; local resume state is retained."""
import json
from urllib.parse import urlparse

from .common import file_hash
from .corpus_io import log


class OutputStore:
    def __init__(self, root, uri=None, client=None):
        self.root, self.client = root, client
        if uri:
            parsed = urlparse(uri)
            if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
                raise ValueError("Use an S3 URI with a bucket and a new prefix")
            self.bucket, self.prefix = parsed.netloc, parsed.path.strip("/") + "/"
            if self.client is None:
                import boto3
                self.client = boto3.client("s3")

    def claim(self, plan):
        if self.client is None:
            return
        owner = {"run_id": plan["run_id"], "settings": plan["settings"]}
        key = self.prefix + "_build.json"
        try:
            saved = self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self.client.exceptions.NoSuchKey:
            if self.client.list_objects_v2(Bucket=self.bucket, Prefix=self.prefix, MaxKeys=1).get("KeyCount", 0):
                raise ValueError("S3 prefix is not empty; choose a new prefix")
            self.client.put_object(Bucket=self.bucket, Key=key, Body=json.dumps(owner).encode(),
                                   ContentType="application/json", IfNoneMatch="*")
        else:
            if json.loads(saved) != owner:
                raise ValueError("S3 prefix belongs to another build; retain its local state or use a new prefix")

    def verify(self, name, info):
        if self.client is None:
            path = self.root / name
            if path.stat().st_size != info["bytes"] or file_hash(path) != info["sha256"]:
                raise ValueError(f"Completed file changed: {name}")
        else:
            head = self.client.head_object(Bucket=self.bucket, Key=self.prefix + name)
            if head["ContentLength"] != info["bytes"] or head.get("Metadata", {}).get("sha256") != info["sha256"]:
                raise ValueError(f"Uploaded file metadata differs: {name}")

    def publish(self, name, info):
        if self.client is not None:
            log(phase="uploading_file", file=name, bytes=info["bytes"])
            self.client.upload_file(str(self.root / name), self.bucket, self.prefix + name,
                                    ExtraArgs={"Metadata": {"sha256": info["sha256"]}})
        self.verify(name, info)

    def prune(self, names):
        # Called only after successful publication and a durable local receipt.
        if self.client is not None:
            for name in names:
                if name.endswith(".jsonl") and name.startswith(("raw/", "sft_low/")):
                    (self.root / name).unlink(missing_ok=True)

    def complete(self, manifest):
        if self.client is not None:
            self.client.put_object(Bucket=self.bucket, Key=self.prefix + "manifest.json",
                                   Body=json.dumps(manifest, sort_keys=True).encode(), ContentType="application/json")
