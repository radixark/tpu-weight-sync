#!/usr/bin/env python3
"""Print the JobSet (as JSON) that runs smoke.sh on a single TPU v7x 2x2x1 CI host."""

import argparse
import json
from pathlib import Path

NAMESPACE = "tpu-ci"
SMOKE_SCRIPT = Path(__file__).with_name("smoke.sh")


def render(*, image: str, sha: str, queue: str, deadline_s: int, run_label: str) -> dict:
    pod_spec = {
        "restartPolicy": "Never",
        "nodeSelector": {
            "cloud.google.com/gke-tpu-accelerator": "tpu7x",
            "cloud.google.com/gke-tpu-topology": "2x2x1",
        },
        "affinity": {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {"matchExpressions": [{"key": "ci-tpu-pool", "operator": "Exists"}]}
                    ]
                }
            }
        },
        "tolerations": [{"key": "google.com/tpu", "operator": "Exists", "effect": "NoSchedule"}],
        "volumes": [
            {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}},
            {"name": "tmp", "emptyDir": {"sizeLimit": "32Gi"}},
        ],
        "containers": [
            {
                "name": "test",
                "image": image,
                "imagePullPolicy": "IfNotPresent",
                "command": ["bash", "-c"],
                "args": [SMOKE_SCRIPT.read_text()],
                "env": [
                    {"name": "TWS_SHA", "value": sha},
                ],
                "resources": {
                    "requests": {"google.com/tpu": "4", "cpu": "4", "memory": "32Gi"},
                    "limits": {"google.com/tpu": "4"},
                },
                "volumeMounts": [
                    {"name": "dshm", "mountPath": "/dev/shm"},
                    {"name": "tmp", "mountPath": "/tmp"},
                ],
            }
        ],
    }
    return {
        "apiVersion": "jobset.x-k8s.io/v1alpha2",
        "kind": "JobSet",
        "metadata": {
            "generateName": "tws-ci-",
            "namespace": NAMESPACE,
            "labels": {
                "kueue.x-k8s.io/queue-name": queue,
                "miles-ci-run": run_label,
            },
        },
        "spec": {
            "ttlSecondsAfterFinished": 3600,
            "failurePolicy": {"maxRestarts": 0},
            "replicatedJobs": [
                {
                    "name": "slice",
                    "replicas": 1,
                    "template": {
                        "spec": {
                            "backoffLimit": 0,
                            "completions": 1,
                            "parallelism": 1,
                            "activeDeadlineSeconds": deadline_s,
                            "template": {
                                "metadata": {"labels": {"app": "tpu-weight-sync-ci"}},
                                "spec": pod_spec,
                            },
                        }
                    },
                }
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--sha", required=True, help="tpu-weight-sync commit to test")
    parser.add_argument("--queue", default="tpu-prgate-1h", help="Kueue LocalQueue in tpu-ci")
    parser.add_argument("--deadline-s", type=int, required=True, help="JobSet activeDeadlineSeconds")
    parser.add_argument("--run-label", required=True, help="Value for miles-ci-run cleanup label")
    args = parser.parse_args()
    print(
        json.dumps(
            render(
                image=args.image,
                sha=args.sha,
                queue=args.queue,
                deadline_s=args.deadline_s,
                run_label=args.run_label,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
