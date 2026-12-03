"""CLI entry point for synthetic data generation."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from incidentmind.config import settings
from incidentmind.data.deployment_generator import generate_deployments
from incidentmind.data.incident_scenarios import generate_incidents
from incidentmind.data.log_generator import generate_logs
from incidentmind.data.metric_generator import generate_metrics
from incidentmind.data.runbook_generator import generate_runbooks
from incidentmind.data.service_topology import generate_topology, save_topology


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic IncidentMind data")
    parser.add_argument("--train", type=int, default=settings.n_incidents_train, help="Number of training incidents")
    parser.add_argument("--val", type=int, default=settings.n_incidents_val, help="Number of validation incidents")
    parser.add_argument("--test", type=int, default=settings.n_incidents_test, help="Number of test incidents")
    parser.add_argument("--seed", type=int, default=settings.random_seed, help="Random seed for reproducibility")
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir, help="Output data directory")
    parser.add_argument("--n-logs", type=int, default=None, help="Number of log entries (default: random 10K-20K)")
    parser.add_argument("--n-deployments", type=int, default=settings.n_deployments, help="Number of deployments")
    parser.add_argument("--n-runbooks", type=int, default=settings.n_runbooks, help="Number of runbooks")
    parser.add_argument("--days", type=int, default=settings.days_of_data, help="Days of metric data")
    parser.add_argument("--interval-seconds", type=int, default=None, help="Seconds between metric samples")
    return parser.parse_args()


def compute_file_hash(path: Path) -> str:
    """Compute SHA256 of file contents."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    args = parse_args()

    # Set up directories
    raw_dir = args.data_dir / "raw"
    processed_dir = args.data_dir / "processed"
    ground_truth_dir = args.data_dir / "ground_truth"
    runbooks_dir = args.data_dir / "runbooks"

    for d in [raw_dir, processed_dir, ground_truth_dir, runbooks_dir]:
        d.mkdir(parents=True, exist_ok=True)


    # 1. Generate service topology
    topology = generate_topology(seed=args.seed)
    topology_path = save_topology(topology, raw_dir)

    # 2. Generate logs
    services = topology.get_service_names()
    logs, logs_path = generate_logs(services, raw_dir, n_logs=args.n_logs, seed=args.seed)

    # 3. Generate metrics
    metrics_df, metrics_path = generate_metrics(
        services, raw_dir, days=args.days, interval_seconds=args.interval_seconds, seed=args.seed
    )

    # 4. Generate deployments
    deployments, deployments_path = generate_deployments(services, raw_dir, n_deployments=args.n_deployments, seed=args.seed)

    # 5. Generate runbooks
    runbooks, runbook_paths = generate_runbooks(services, runbooks_dir, n_runbooks=args.n_runbooks, seed=args.seed)

    # 6. Generate incident scenarios (ground truth - separate from operational data)
    incidents, incidents_path = generate_incidents(
        services, topology, ground_truth_dir,
        n_train=args.train, n_val=args.val, n_test=args.test,
        seed=args.seed
    )
    train_count = sum(1 for i in incidents if i["split"] == "train")
    val_count = sum(1 for i in incidents if i["split"] == "val")
    test_count = sum(1 for i in incidents if i["split"] == "test")

    # Create manifest with checksums
    manifest = {
        "generated_at": datetime.now().isoformat(),
        "seed": args.seed,
        "config": {
            "n_services": len(services),
            "n_logs": len(logs),
            "n_metric_records": len(metrics_df),
            "n_deployments": len(deployments),
            "n_runbooks": len(runbooks),
            "n_incidents_train": train_count,
            "n_incidents_val": val_count,
            "n_incidents_test": test_count,
        },
        "files": {},
    }

    for path in [topology_path, logs_path, metrics_path, deployments_path, incidents_path]:
        manifest["files"][path.name] = {
            "path": str(path.relative_to(args.data_dir)),
            "sha256": compute_file_hash(path),
        }

    for rb_path in runbook_paths:
        manifest["files"][rb_path.name] = {
            "path": str(rb_path.relative_to(args.data_dir)),
            "sha256": compute_file_hash(rb_path),
        }

    manifest_path = args.data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))



if __name__ == "__main__":
    main()