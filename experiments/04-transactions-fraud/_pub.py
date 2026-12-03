
import boto3, pathlib
c = boto3.client("s3", endpoint_url="http://seaweedfs:8333")
src = pathlib.Path("/app/datasets/transactions-fraud/clean")
for f in sorted(src.glob("*")):
    c.upload_file(str(f), "datasets", f"transactions-fraud/clean/{f.name}")
    print("put", f.name, f.stat().st_size)
print(sorted(o["Key"] for o in c.list_objects_v2(Bucket="datasets", Prefix="transactions-fraud/clean/").get("Contents", [])))
