"""Unit tests for synthetic data generation."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from jsonschema import ValidationError

from incidentmind.config import settings
from incidentmind.data.deployment_generator import (
    DEPLOYMENT_SCHEMA,
    DeploymentGenerator,
)
from incidentmind.data.generate import main as generate_main
from incidentmind.data.incident_scenarios import (
    INCIDENT_SCHEMA,
    IncidentScenarioGenerator,
    generate_incidents,
)
from incidentmind.data.log_generator import (
    LOG_SCHEMA,
    LogGenerator,
)
from incidentmind.data.metric_generator import (
    METRIC_SCHEMA,
    MetricGenerator,
)
from incidentmind.data.runbook_generator import (
    RUNBOOK_SCHEMA,
    RunbookGenerator,
)
from incidentmind.data.service_topology import (
    TOPOLOGY_SCHEMA,
    ServiceTopology,
    generate_topology,
    save_topology,
)


class TestServiceTopology:
    """Tests for service topology generation and validation."""

    def test_generate_topology_returns_service_topology(self):
        topology = generate_topology(seed=42)
        assert isinstance(topology, ServiceTopology)
        assert topology.graph.number_of_nodes() == 5
        assert topology.graph.number_of_edges() == 7

    def test_topology_has_expected_services(self):
        topology = generate_topology(seed=42)
        service_names = topology.get_service_names()
        expected = {"api-gateway", "auth-service", "payment-service", "inventory-service", "notification-service"}
        assert set(service_names) == expected

    def test_topology_has_expected_dependencies(self):
        topology = generate_topology(seed=42)
        edges = list(topology.graph.edges(data=True))
        edge_types = {data["type"] for _, _, data in edges}
        assert edge_types == {"DEPENDS_ON", "CALLS"}

    def test_topology_gateway_depends_on_all_services(self):
        topology = generate_topology(seed=42)
        deps = topology.get_dependencies("api-gateway")
        assert set(deps) == {"auth-service", "payment-service", "inventory-service", "notification-service"}

    def test_topology_payment_calls_inventory_and_notification(self):
        topology = generate_topology(seed=42)
        deps = topology.get_dependencies("payment-service")
        assert set(deps) == {"inventory-service", "notification-service"}

    def test_topology_inventory_calls_notification(self):
        topology = generate_topology(seed=42)
        deps = topology.get_dependencies("inventory-service")
        assert deps == ["notification-service"]

    def test_topology_to_dict_serializes_correctly(self):
        topology = generate_topology(seed=42)
        data = topology.to_dict()
        assert "services" in data
        assert "dependencies" in data
        assert "metadata" in data
        assert len(data["services"]) == 5
        assert len(data["dependencies"]) == 7

    def test_topology_save_and_load_roundtrip(self):
        topology = generate_topology(seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "topology.json"
            topology.save(path)
            loaded = ServiceTopology.load(path)
            assert loaded.checksum() == topology.checksum()

    def test_topology_schema_validation_passes(self):
        topology = generate_topology(seed=42)
        data = topology.to_dict()
        # Should not raise
        from jsonschema import validate
        validate(instance=data, schema=TOPOLOGY_SCHEMA)

    def test_topology_schema_validation_fails_on_missing_required(self):
        invalid = {"services": [], "dependencies": []}
        from jsonschema import validate
        with pytest.raises(ValidationError):
            validate(instance=invalid, schema=TOPOLOGY_SCHEMA)

    def test_topology_reproducibility_same_seed(self):
        t1 = generate_topology(seed=123)
        t2 = generate_topology(seed=123)
        assert t1.checksum() == t2.checksum()

    def test_topology_different_seeds_produce_different_results(self):
        t1 = generate_topology(seed=123)
        t2 = generate_topology(seed=456)
        assert t1.checksum() != t2.checksum()

    def test_save_topology_returns_path(self):
        topology = generate_topology(seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_topology(topology, Path(tmp))
            assert path.exists()
            assert path.name == "topology.json"


class TestLogGenerator:
    """Tests for log generation and validation."""

    def test_log_generator_initialization(self):
        services = ["svc1", "svc2"]
        gen = LogGenerator(services, seed=42)
        assert gen.services == services

    def test_generate_log_entry_has_required_fields(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        entry = gen.generate_log_entry(np.datetime64("2024-01-01T00:00:00"), "api-gateway")
        required = ["timestamp", "level", "service", "message", "trace_id", "span_id", "metadata"]
        for field in required:
            assert field in entry

    def test_generate_log_entry_level_in_allowed_values(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        entry = gen.generate_log_entry(np.datetime64("2024-01-01T00:00:00"), "api-gateway")
        assert entry["level"] in ["INFO", "WARN", "ERROR"]

    def test_generate_log_entry_service_matches_input(self):
        gen = LogGenerator(["api-gateway", "auth-service"], seed=42)
        entry = gen.generate_log_entry(np.datetime64("2024-01-01T00:00:00"), "auth-service")
        assert entry["service"] == "auth-service"

    def test_generate_log_entry_timestamp_format(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        entry = gen.generate_log_entry(np.datetime64("2024-01-01T12:30:45"), "api-gateway")
        # Should be ISO format with milliseconds
        assert "T" in entry["timestamp"]
        assert "Z" in entry["timestamp"] or "+" in entry["timestamp"] or entry["timestamp"].endswith("000")

    def test_generate_logs_returns_list_of_correct_length(self):
        gen = LogGenerator(["api-gateway", "auth-service"], seed=42)
        logs = gen.generate_logs(n_logs=100, days=1)
        assert len(logs) == 100

    def test_generate_logs_respects_n_logs_parameter(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs(n_logs=50)
        assert len(logs) == 50

    def test_generate_logs_defaults_to_config_range(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs()
        assert settings.n_logs_min <= len(logs) <= settings.n_logs_max

    def test_generate_logs_sorted_by_timestamp(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs(n_logs=1000)
        timestamps = [log["timestamp"] for log in logs]
        assert timestamps == sorted(timestamps)

    def test_generate_logs_all_entries_validate_against_schema(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs(n_logs=100)
        for log in logs:
            from jsonschema import validate
            validate(instance=log, schema=LOG_SCHEMA)

    def test_generate_logs_distributes_across_services(self):
        services = ["api-gateway", "auth-service", "payment-service"]
        gen = LogGenerator(services, seed=42)
        logs = gen.generate_logs(n_logs=3000)
        service_counts = {svc: sum(1 for log in logs if log["service"] == svc) for svc in services}
        # Each service should have at least some logs
        for count in service_counts.values():
            assert count > 0

    def test_generate_logs_level_distribution_matches_weights(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs(n_logs=10000)
        level_counts = {level: sum(1 for log in logs if log["level"] == level) for level in ["INFO", "WARN", "ERROR"]}
        # INFO should be most common (weight 0.7)
        assert level_counts["INFO"] > level_counts["WARN"]
        assert level_counts["INFO"] > level_counts["ERROR"]

    def test_log_message_contains_service_specific_content(self):
        gen = LogGenerator(["payment-service"], seed=42)
        logs = gen.generate_logs(n_logs=100)
        # Payment service logs should contain payment-related terms
        messages = " ".join(log["message"] for log in logs)
        assert any(term in messages.lower() for term in ["payment", "card", "refund", "gateway"])

    def test_log_trace_ids_unique(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs(n_logs=100)
        trace_ids = [log["trace_id"] for log in logs]
        assert len(trace_ids) == len(set(trace_ids))

    def test_save_logs_creates_jsonl_file(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs(n_logs=10)
        with tempfile.TemporaryDirectory() as tmp:
            path = gen.save_logs(logs, Path(tmp))
            assert path.exists()
            assert path.name == "logs.jsonl"
            # Verify valid JSONL
            with path.open() as f:
                for line in f:
                    json.loads(line)

    def test_log_checksum_consistent(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs(n_logs=100)
        assert gen.checksum(logs) == gen.checksum(logs)

    def test_log_reproducibility_same_seed(self):
        gen1 = LogGenerator(["api-gateway"], seed=42)
        gen2 = LogGenerator(["api-gateway"], seed=42)
        logs1 = gen1.generate_logs(n_logs=50)
        logs2 = gen2.generate_logs(n_logs=50)
        assert gen1.checksum(logs1) == gen2.checksum(logs2)


class TestMetricGenerator:
    """Tests for metric generation and validation."""

    def test_metric_generator_initialization(self):
        services = ["svc1", "svc2"]
        gen = MetricGenerator(services, seed=42)
        assert gen.services == services
        assert len(gen.service_profiles) == 2

    def test_service_profiles_have_all_metrics(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        profile = gen.service_profiles["api-gateway"]
        for metric in settings.metric_names:
            assert metric in profile
            assert all(k in profile[metric] for k in ["base", "daily_amplitude", "noise"])

    def test_generate_metrics_returns_dataframe(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_generate_metrics_has_required_columns(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        required = ["timestamp", "service", "metric", "value", "unit"]
        for col in required:
            assert col in df.columns

    def test_generate_metrics_all_records_validate(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        for _, row in df.iterrows():
            from jsonschema import validate
            validate(instance=row.to_dict(), schema=METRIC_SCHEMA)

    def test_generate_metrics_correct_row_count(self):
        services = ["api-gateway", "auth-service"]
        gen = MetricGenerator(services, seed=42)
        df = gen.generate_metrics(days=1, interval_seconds=3600)  # 1 hour intervals
        # 24 hours * 2 services * 4 metrics = 192 rows
        expected = 24 * len(services) * len(settings.metric_names)
        assert len(df) == expected

    def test_generate_metrics_all_services_present(self):
        services = ["api-gateway", "auth-service", "payment-service"]
        gen = MetricGenerator(services, seed=42)
        df = gen.generate_metrics(days=1)
        assert set(df["service"].unique()) == set(services)

    def test_generate_metrics_all_metric_types_present(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        assert set(df["metric"].unique()) == set(settings.metric_names)

    def test_generate_metrics_values_positive(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        for metric in ["latency_p99", "cpu_usage", "memory_usage"]:
            vals = df[df["metric"] == metric]["value"]
            assert (vals > 0).all()
        # error_rate can be 0
        vals = df[df["metric"] == "error_rate"]["value"]
        assert (vals >= 0).all()

    def test_generate_metrics_units_correct(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        assert (df[df["metric"] == "latency_p99"]["unit"] == "ms").all()
        for metric in ["error_rate", "cpu_usage", "memory_usage"]:
            assert (df[df["metric"] == metric]["unit"] == "%").all()

    def test_generate_metrics_daily_seasonality(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=2, interval_seconds=3600)
        # Check latency has daily pattern (higher at 14:00 than 04:00)
        latency = df[df["metric"] == "latency_p99"]
        # This is a basic check - values should vary
        assert latency["value"].std() > 0

    def test_save_metrics_creates_parquet_file(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = gen.save_metrics(df, Path(tmp))
            assert path.exists()
            assert path.name == "metrics.parquet"
            # Verify readable
            loaded = pd.read_parquet(path)
            assert len(loaded) == len(df)

    def test_metric_checksum_consistent(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        assert gen.checksum(df) == gen.checksum(df)

    def test_metric_reproducibility_same_seed(self):
        gen1 = MetricGenerator(["api-gateway"], seed=42)
        gen2 = MetricGenerator(["api-gateway"], seed=42)
        df1 = gen1.generate_metrics(days=1)
        df2 = gen2.generate_metrics(days=1)
        assert gen1.checksum(df1) == gen2.checksum(df2)


class TestDeploymentGenerator:
    """Tests for deployment generation and validation."""

    def test_deployment_generator_initialization(self):
        services = ["svc1", "svc2"]
        gen = DeploymentGenerator(services, seed=42)
        assert gen.services == services

    def test_generate_deployment_has_required_fields(self):
        gen = DeploymentGenerator(["api-gateway"], seed=42)
        dep = gen.generate_deployment(np.datetime64("2024-01-01T12:00:00"))
        required = ["deployment_id", "timestamp", "version", "services", "status", "duration_seconds", "triggered_by", "metadata"]
        for field in required:
            assert field in dep

    def test_generate_deployment_version_format(self):
        gen = DeploymentGenerator(["api-gateway"], seed=42)
        dep = gen.generate_deployment(np.datetime64("2024-01-01T12:00:00"))
        assert dep["version"].startswith(settings.deployment_version_prefix)
        parts = dep["version"][1:].split(".")
        assert len(parts) == 3
        assert all(p.isdigit() for p in parts)

    def test_generate_deployment_services_subset_of_input(self):
        services = ["api-gateway", "auth-service", "payment-service"]
        gen = DeploymentGenerator(services, seed=42)
        dep = gen.generate_deployment(np.datetime64("2024-01-01T12:00:00"))
        assert set(dep["services"]).issubset(set(services))
        assert len(dep["services"]) >= settings.deployment_services_min
        assert len(dep["services"]) <= settings.deployment_services_max

    def test_generate_deployment_status_in_allowed(self):
        gen = DeploymentGenerator(["api-gateway"], seed=42)
        dep = gen.generate_deployment(np.datetime64("2024-01-01T12:00:00"))
        assert dep["status"] in ["success", "failed", "rolled_back"]

    def test_generate_deployment_duration_positive(self):
        gen = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        dep = gen.generate_deployment(np.datetime64("2024-01-01T12:00:00"))
        assert dep["duration_seconds"] >= 1

    def test_generate_deployments_returns_correct_count(self):
        gen = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        deployments = gen.generate_deployments(n_deployments=10)
        assert len(deployments) == 10

    def test_generate_deployments_sorted_by_timestamp(self):
        gen = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        deployments = gen.generate_deployments(n_deployments=20)
        timestamps = [d["timestamp"] for d in deployments]
        assert timestamps == sorted(timestamps)

    def test_generate_deployments_all_validate(self):
        gen = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        deployments = gen.generate_deployments(n_deployments=20)
        for dep in deployments:
            from jsonschema import validate
            validate(instance=dep, schema=DEPLOYMENT_SCHEMA)

    def test_generate_deployments_spread_across_time_window(self):
        gen = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        deployments = gen.generate_deployments(n_deployments=20, days=7)
        first = np.datetime64(deployments[0]["timestamp"])
        last = np.datetime64(deployments[-1]["timestamp"])
        # Should span most of the 7 days
        span_days = (last - first) / np.timedelta64(1, "D")
        assert span_days > 5  # At least 5 days span

    def test_generate_deployments_status_distribution(self):
        gen = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        deployments = gen.generate_deployments(n_deployments=1000)
        statuses = [d["status"] for d in deployments]
        success_rate = statuses.count("success") / len(statuses)
        assert 0.80 <= success_rate <= 0.90  # Around 85% success

    def test_save_deployments_creates_jsonl_file(self):
        gen = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        deployments = gen.generate_deployments(n_deployments=10)
        with tempfile.TemporaryDirectory() as tmp:
            path = gen.save_deployments(deployments, Path(tmp))
            assert path.exists()
            assert path.name == "deployments.jsonl"
            with path.open() as f:
                for line in f:
                    json.loads(line)

    def test_deployment_checksum_consistent(self):
        gen = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        deployments = gen.generate_deployments(n_deployments=20)
        assert gen.checksum(deployments) == gen.checksum(deployments)

    def test_deployment_reproducibility_same_seed(self):
        gen1 = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        gen2 = DeploymentGenerator(["api-gateway", "auth-service", "payment-service"], seed=42)
        dep1 = gen1.generate_deployments(n_deployments=20)
        dep2 = gen2.generate_deployments(n_deployments=20)
        assert gen1.checksum(dep1) == gen2.checksum(dep2)


class TestRunbookGenerator:
    """Tests for runbook generation and validation."""

    def test_runbook_generator_initialization(self):
        services = ["svc1", "svc2"]
        gen = RunbookGenerator(services, seed=42)
        assert gen.services == services

    def test_generate_runbook_has_required_fields(self):
        gen = RunbookGenerator(["api-gateway"], seed=42)
        rb = gen.generate_runbook("api-gateway", "rb-001")
        required = ["runbook_id", "title", "service", "sections", "tags", "last_updated"]
        for field in required:
            assert field in rb

    def test_generate_runbook_sections_complete(self):
        gen = RunbookGenerator(["api-gateway"], seed=42)
        rb = gen.generate_runbook("api-gateway", "rb-001")
        for section in ["symptoms", "causes", "remediation"]:
            assert section in rb["sections"]
            assert isinstance(rb["sections"][section], list)
            assert len(rb["sections"][section]) >= 1

    def test_generate_runbook_service_specific_content(self):
        gen = RunbookGenerator(["payment-service"], seed=42)
        rb = gen.generate_runbook("payment-service", "rb-001")
        # Should use payment-service template
        all_text = " ".join(rb["sections"]["symptoms"] + rb["sections"]["causes"] + rb["sections"]["remediation"])
        assert any(term in all_text.lower() for term in ["payment", "gateway", "refund", "charge"])

    def test_generate_runbooks_distributes_across_services(self):
        services = ["api-gateway", "auth-service", "payment-service"]
        gen = RunbookGenerator(services, seed=42)
        runbooks = gen.generate_runbooks(n_runbooks=15)
        service_counts = {svc: sum(1 for rb in runbooks if rb["service"] == svc) for svc in services}
        # Each service should have at least 1 runbook
        for count in service_counts.values():
            assert count >= 1

    def test_generate_runbooks_respects_n_runbooks(self):
        gen = RunbookGenerator(["api-gateway"], seed=42)
        runbooks = gen.generate_runbooks(n_runbooks=10)
        assert len(runbooks) == 10

    def test_generate_runbooks_all_validate(self):
        gen = RunbookGenerator(["api-gateway"], seed=42)
        runbooks = gen.generate_runbooks(n_runbooks=10)
        for rb in runbooks:
            from jsonschema import validate
            validate(instance=rb, schema=RUNBOOK_SCHEMA)

    def test_to_markdown_produces_valid_format(self):
        gen = RunbookGenerator(["api-gateway"], seed=42)
        rb = gen.generate_runbook("api-gateway", "rb-001")
        md = gen.to_markdown(rb)
        assert md.startswith("# ")
        assert "**Runbook ID**: rb-001" in md
        assert "**Service**: api-gateway" in md
        assert "## Symptoms" in md
        assert "## Causes" in md
        assert "## Remediation" in md

    def test_save_runbooks_creates_markdown_files(self):
        gen = RunbookGenerator(["api-gateway"], seed=42)
        runbooks = gen.generate_runbooks(n_runbooks=5)
        with tempfile.TemporaryDirectory() as tmp:
            paths = gen.save_runbooks(runbooks, Path(tmp))
            assert len(paths) == 5
            for path in paths:
                assert path.exists()
                assert path.suffix == ".md"
                content = path.read_text()
                assert content.startswith("# ")

    def test_runbook_checksum_consistent(self):
        gen = RunbookGenerator(["api-gateway"], seed=42)
        runbooks = gen.generate_runbooks(n_runbooks=10)
        assert gen.checksum(runbooks) == gen.checksum(runbooks)

    def test_runbook_reproducibility_same_seed(self):
        gen1 = RunbookGenerator(["api-gateway"], seed=42)
        gen2 = RunbookGenerator(["api-gateway"], seed=42)
        rb1 = gen1.generate_runbooks(n_runbooks=10)
        rb2 = gen2.generate_runbooks(n_runbooks=10)
        assert gen1.checksum(rb1) == gen2.checksum(rb2)


class TestIncidentScenarioGenerator:
    """Tests for incident scenario generation and validation."""

    def test_incident_generator_initialization(self, topology):
        services = ["api-gateway", "auth-service"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        assert gen.services == services
        assert gen.topology is topology

    def test_generate_incident_has_required_fields(self, topology):
        services = ["api-gateway", "auth-service"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        inc = gen.generate_incident("train")
        required = ["incident_id", "timestamp", "root_cause_service", "root_cause_type", "description", "affected_services", "split", "severity", "duration_minutes", "metadata"]
        for field in required:
            assert field in inc

    def test_generate_incident_root_cause_type_valid(self, topology):
        services = ["api-gateway", "auth-service"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        inc = gen.generate_incident("train")
        assert inc["root_cause_type"] in ["deployment", "config", "dependency", "resource", "code"]

    def test_generate_incident_split_matches_input(self, topology):
        services = ["api-gateway", "auth-service"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        inc = gen.generate_incident("val")
        assert inc["split"] == "val"

    def test_generate_incident_affected_services_includes_root_cause(self, topology):
        services = ["api-gateway", "auth-service", "payment-service"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        inc = gen.generate_incident("train")
        assert inc["root_cause_service"] in inc["affected_services"]

    def test_generate_incident_severity_valid(self, topology):
        services = ["api-gateway"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        inc = gen.generate_incident("train")
        assert inc["severity"] in ["low", "medium", "high", "critical"]

    def test_generate_incident_duration_positive(self, topology):
        services = ["api-gateway"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        inc = gen.generate_incident("train")
        assert inc["duration_minutes"] >= 1

    def test_generate_incidents_returns_correct_split_counts(self, topology):
        services = ["api-gateway", "auth-service"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        incidents = gen.generate_incidents(n_train=20, n_val=10, n_test=5)
        train = [i for i in incidents if i["split"] == "train"]
        val = [i for i in incidents if i["split"] == "val"]
        test = [i for i in incidents if i["split"] == "test"]
        assert len(train) == 20
        assert len(val) == 10
        assert len(test) == 5

    def test_generate_incidents_all_validate(self, topology):
        services = ["api-gateway"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        incidents = gen.generate_incidents(n_train=5, n_val=3, n_test=2)
        for inc in incidents:
            from jsonschema import validate
            validate(instance=inc, schema=INCIDENT_SCHEMA)

    def test_generate_incidents_splits_shuffled(self, topology):
        services = ["api-gateway"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        incidents = gen.generate_incidents(n_train=10, n_val=5, n_test=3)
        # Check they're not in strict temporal order within splits
        train_times = [np.datetime64(i["timestamp"]) for i in incidents if i["split"] == "train"]
        assert train_times != sorted(train_times)  # Should be shuffled

    def test_generate_incidents_timestamps_within_window(self, topology):
        services = ["api-gateway"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        incidents = gen.generate_incidents(n_train=10, n_val=5, n_test=3)
        for inc in incidents:
            ts = np.datetime64(inc["timestamp"])
            assert ts >= np.datetime64("2024-01-01T00:00:00")
            assert ts <= np.datetime64("2024-01-08T00:00:00")

    def test_generate_incidents_root_cause_types_distributed(self, topology):
        services = ["api-gateway", "auth-service", "payment-service"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        incidents = gen.generate_incidents(n_train=100, n_val=50, n_test=50)
        types = [i["root_cause_type"] for i in incidents]
        # All 5 types should appear
        assert set(types) == {"deployment", "config", "dependency", "resource", "code"}

    def test_save_incidents_creates_jsonl_in_ground_truth(self, topology):
        services = ["api-gateway"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        incidents = gen.generate_incidents(n_train=5, n_val=3, n_test=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = gen.save_incidents(incidents, Path(tmp))
            assert path.exists()
            assert path.name == "incidents.jsonl"
            with path.open() as f:
                lines = f.readlines()
                assert len(lines) == 10

    def test_incident_checksum_consistent(self, topology):
        services = ["api-gateway"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        incidents = gen.generate_incidents(n_train=10, n_val=5, n_test=3)
        assert gen.checksum(incidents) == gen.checksum(incidents)

    def test_incident_reproducibility_same_seed(self, topology):
        services = ["api-gateway"]
        gen1 = IncidentScenarioGenerator(services, topology, seed=42)
        gen2 = IncidentScenarioGenerator(services, topology, seed=42)
        inc1 = gen1.generate_incidents(n_train=10, n_val=5, n_test=3)
        inc2 = gen2.generate_incidents(n_train=10, n_val=5, n_test=3)
        assert gen1.checksum(inc1) == gen2.checksum(inc2)

    def test_incident_ground_truth_no_leakage_into_operational_data(self, topology):
        """Verify incident labels are not embedded in generated operational data."""
        services = ["api-gateway", "auth-service"]
        gen = IncidentScenarioGenerator(services, topology, seed=42)
        incidents = gen.generate_incidents(n_train=5, n_val=3, n_test=2)

        # Check that incident descriptions don't contain specific root cause labels
        # that could leak into log messages or metric values
        for inc in incidents:
            desc = inc["description"].lower()
            # These are internal labels, should not appear in operational data
            assert "root_cause_service" not in desc
            assert "root_cause_type" not in desc
            assert "split" not in desc


class TestGenerateCLI:
    """Tests for the generate.py CLI entry point."""

    def test_generate_creates_all_expected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            # Run with minimal counts for speed
            import sys
            sys.argv = ["generate.py", "--train", "2", "--val", "1", "--test", "1", "--data-dir", str(data_dir), "--n-logs", "100", "--n-deployments", "5", "--n-runbooks", "5", "--days", "1"]
            generate_main()

            # Check all expected files exist
            assert (data_dir / "raw" / "topology.json").exists()
            assert (data_dir / "raw" / "logs.jsonl").exists()
            assert (data_dir / "raw" / "metrics.parquet").exists()
            assert (data_dir / "raw" / "deployments.jsonl").exists()
            assert (data_dir / "runbooks" / "rb-001.md").exists()
            assert (data_dir / "ground_truth" / "incidents.jsonl").exists()
            assert (data_dir / "manifest.json").exists()

    def test_generate_manifest_contains_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            import sys
            sys.argv = ["generate.py", "--train", "1", "--val", "1", "--test", "1", "--data-dir", str(data_dir), "--n-logs", "50", "--n-deployments", "3", "--n-runbooks", "3", "--days", "1"]
            generate_main()

            manifest = json.loads((data_dir / "manifest.json").read_text())
            assert "generated_at" in manifest
            assert "seed" in manifest
            assert "config" in manifest
            assert "files" in manifest
            for _fname, info in manifest["files"].items():
                assert "path" in info
                assert "sha256" in info
                assert len(info["sha256"]) == 64  # SHA256 hex length

    def test_generate_reproducible_with_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp1:
            data_dir1 = Path(tmp1) / "data"
            import sys
            sys.argv = ["generate.py", "--train", "2", "--val", "1", "--test", "1", "--data-dir", str(data_dir1), "--n-logs", "100", "--days", "1", "--interval-seconds", "3600", "--seed", "123"]
            generate_main()
            manifest1 = json.loads((data_dir1 / "manifest.json").read_text())

        with tempfile.TemporaryDirectory() as tmp2:
            data_dir2 = Path(tmp2) / "data"
            sys.argv = ["generate.py", "--train", "2", "--val", "1", "--test", "1", "--data-dir", str(data_dir2), "--n-logs", "100", "--days", "1", "--interval-seconds", "3600", "--seed", "123"]
            generate_main()
            manifest2 = json.loads((data_dir2 / "manifest.json").read_text())

            assert manifest1["seed"] == manifest2["seed"] == 123
            for fname in manifest1["files"]:
                assert manifest1["files"][fname]["sha256"] == manifest2["files"][fname]["sha256"]


class TestNoLabelLeakage:
    """Cross-cutting tests to ensure ground truth labels never leak into operational data."""

    def test_logs_contain_no_incident_labels(self):
        gen = LogGenerator(["api-gateway"], seed=42)
        logs = gen.generate_logs(n_logs=1000)
        all_messages = " ".join(log["message"].lower() for log in logs)
        # Ground truth labels should never appear in log messages
        forbidden_substring = ["root_cause", "incident_id", "split="]
        for term in forbidden_substring:
            assert term not in all_messages
        forbidden_words = ["train", "val", "test"]
        import re
        for word in forbidden_words:
            assert not re.search(rf"\b{word}\b", all_messages)

    def test_metrics_contain_no_incident_labels(self):
        gen = MetricGenerator(["api-gateway"], seed=42)
        df = gen.generate_metrics(days=1)
        # Metrics are numeric, but check metadata if any
        for _, row in df.iterrows():
            for val in row.values:
                if isinstance(val, str):
                    forbidden = ["root_cause", "incident_id", "split="]
                    for term in forbidden:
                        assert term not in val.lower()

    def test_deployments_contain_no_incident_labels(self):
        gen = DeploymentGenerator(["api-gateway"], seed=42)
        deployments = gen.generate_deployments(n_deployments=50)
        for dep in deployments:
            for val in dep.values():
                if isinstance(val, str):
                    forbidden = ["root_cause", "incident_id", "split="]
                    for term in forbidden:
                        assert term not in val.lower()

    def test_runbooks_contain_no_incident_labels(self):
        gen = RunbookGenerator(["api-gateway"], seed=42)
        runbooks = gen.generate_runbooks(n_runbooks=10)
        for rb in runbooks:
            all_text = " ".join(
                rb["sections"]["symptoms"] + rb["sections"]["causes"] + rb["sections"]["remediation"]
            ).lower()
            forbidden = ["root_cause", "incident_id", "split="]
            for term in forbidden:
                assert term not in all_text

    def test_incidents_saved_to_separate_ground_truth_directory(self):
        """Verify incidents are saved to ground_truth/, not raw/."""
        from incidentmind.data.service_topology import generate_topology

        topology = generate_topology(seed=42)
        services = topology.get_service_names()

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            raw_dir = data_dir / "raw"
            gt_dir = data_dir / "ground_truth"
            generate_incidents(services, topology, gt_dir, n_train=5, n_val=3, n_test=2)

            assert (gt_dir / "incidents.jsonl").exists()
            assert not (raw_dir / "incidents.jsonl").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])