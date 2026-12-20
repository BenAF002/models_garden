"""
Utility functions for MLflow tracking and experiment management.
"""
import inspect

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities import Experiment
from mlflow.entities.run import Run
from mlflow.entities.metric import Metric
from typing import Any, Callable
import tracking  # noqa: F401  (pins mlflow to the repo-level data/ folder on import)


def _resolve_client() -> MlflowClient:
    """Find an MlflowClient for the code that is calling into this module.

    Resolution order:
      1. Walk up the call stack, skipping frames in this module, and look in each frame's locals and
         globals (in a notebook the globals are the notebook's namespace) for a FlowToolsClient,
         then any MlflowClient. The nearest frame wins.
      2. Fall back to a fresh client on the current tracking URI (pinned by `tracking` on import).
    """
    frame = inspect.currentframe()
    try:
        frame = frame.f_back if frame else None
        while frame is not None:
            if frame.f_globals.get("__name__") != __name__:
                namespaces = (frame.f_locals, frame.f_globals)
                for client_type in (FlowToolsClient, MlflowClient):
                    for ns in namespaces:
                        found = next((v for v in list(ns.values()) if isinstance(v, client_type)), None)
                        if found is not None:
                            return found
            frame = frame.f_back
    finally:
        del frame  # avoid reference cycles through frame objects
    return MlflowClient(tracking_uri=mlflow.get_tracking_uri())



class FlowToolsMetric:
    """Light wrapper for MLflow metric entity."""
    def __init__(self, name: str, value: Any, histories: Callable[[], dict[str, list[Metric]]] | None = None):
        self.name = name
        self.value = value
        self._histories = histories  # callable returning {name: history}; cached by the run, so one fetch total

    @property
    def history(self) -> list[Metric] | None:
        """Full history of this metric; fetched on first access (shared across the run's metrics)."""
        return self._histories().get(self.name) if self._histories else None

    def __repr__(self):
        return f"FlowToolsMetric(name={self.name}, value={self.value})"

    def plot_metric(self):
        """Plot the history of a specific metric for the run."""
        import matplotlib.pyplot as plt

        if  self.history is None:
            raise ValueError(f"No history found for metric '{self.name}'")

        values = [m.value for m in self.history]
        steps = [m.step for m in self.history]

        plt.figure(figsize=(10, 5))
        plt.plot(steps, values, marker='o')
        plt.title(f"Metric History: {self.name}")
        plt.xlabel("Step")
        plt.ylabel("Value")
        plt.grid(True);


class FlowToolsMetrics:
    """Wrapper class for a collection of FlowToolsMetric objects."""
    def __init__(self, metrics: dict[str, FlowToolsMetric]):
        self._metrics = metrics
        # expose each metric as an attribute for easy access
        for metric in metrics.values():
            setattr(self, metric.name, metric)

    def __getitem__(self, name: str) -> FlowToolsMetric:
        return self._metrics[name]

    def __iter__(self):
        return iter(self._metrics.values())

    def __contains__(self, name):
        return name in self._metrics

    def __len__(self):
        return len(self._metrics)

    def keys(self):
        return self._metrics.keys()

    def __repr__(self):
        return f"FlowToolsMetrics(metrics={list(self._metrics.keys())})"



class FlowToolsRun(Run):
    """Wrapper class for MLflow Run entity with additional utility functions and attributes."""
    def __init__(self, run: Run, client: MlflowClient | None = None):
        super().__init__(run.info, run.data, run.inputs, run.outputs)
        self._run = run
        self._client = client  # set by FlowToolsClient so the run always uses the client that created it
        self._metric_histories = None  # loaded once, on first access
        # Names and latest values are already in run.data, so the attributes exist (and tab-complete)
        # immediately; only each metric's .history hits the network, lazily and once per run.
        self.metrics = FlowToolsMetrics({
            name: FlowToolsMetric(name, value, lambda: self.metric_histories)
            for name, value in run.data.metrics.items()
        })

    def _get_metric_histories(self):
        """Unravel metric histories for all metrics in the run."""
        client = self._client or _resolve_client()
        run_id = self._run.info.run_id
        return {metric: client.get_metric_history(run_id, metric) for metric in self._run.data.metrics}

    @classmethod
    def _properties(cls):
        # Only Run's own properties; keeps the lazy, network-hitting metrics/metric_histories
        # out of repr()/iteration/to_dictionary.
        return Run._properties()

    @property
    def metric_histories(self):
        if self._metric_histories is None:
            self._metric_histories = self._get_metric_histories()
        return self._metric_histories



class FlowToolsClient(MlflowClient):
    """Wrapper class for MLflow client with additional utility functions."""
    def __init__(self):
        super().__init__()

    # ------------------------------------------------------------------
    # Resolution helpers (shared by fetch_run / find_runs)
    # ------------------------------------------------------------------
    def _resolve_experiment(
        self,
        experiment_id: str | None = None,
        experiment_name: str | None = None,
    ) -> Experiment:
        """Resolve an experiment: ID, else name, else raise."""
        if experiment_id is not None:
            experiment = self.get_experiment(experiment_id)
            if experiment is None:
                raise ValueError(f"Experiment with ID '{experiment_id}' not found.")
            return experiment
        if experiment_name is not None:
            experiment = self.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise ValueError(f"Experiment with name '{experiment_name}' not found.")
            return experiment
        raise ValueError("Provide experiment_id or experiment_name.")

    def _resolve_run(
        self,
        experiment: Experiment,
        run_id: str | None = None,
        run_name: str | None = None,
    ) -> FlowToolsRun:
        """Resolve a run within an experiment: ID, else name (most recent match), else the
        active run (if it is in this experiment), else the most recent run, else raise."""
        if run_id is not None:
            run = super().get_run(run_id)
            if run.info.experiment_id != experiment.experiment_id:
                raise ValueError(f"Run '{run_id}' does not belong to experiment '{experiment.experiment_id}'.")
            return FlowToolsRun(run, client=self)

        if run_name is not None:
            escaped_name = run_name.replace("\\", "\\\\").replace("'", "\\'")
            runs = self._search(
                experiment.experiment_id,
                filter_string=f"tags.mlflow.runName = '{escaped_name}'",
                order_by=["attributes.start_time DESC"],
                max_results=1,
            )
            if not runs:
                raise ValueError(f"No run named '{run_name}' found in experiment '{experiment.experiment_id}'.")
            return runs[0]

        active = mlflow.active_run()
        if active is not None and active.info.experiment_id == experiment.experiment_id:
            return FlowToolsRun(super().get_run(active.info.run_id), client=self)

        runs = self._search(
            experiment.experiment_id,
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            raise ValueError(f"No runs found in experiment '{experiment.experiment_id}'.")
        return runs[0]

    def _search(self, experiment_id: str, **kwargs) -> list[FlowToolsRun]:
        """Search one (already resolved) experiment and wrap the results."""
        res = super().search_runs(experiment_ids=[experiment_id], **kwargs)
        return [FlowToolsRun(r, client=self) for r in res]

    def fetch_run(
        self,
        run_id: str | None = None,
        experiment_id: str | None = None,
        run_name: str | None = None,
        experiment_name: str | None = None,
    ) -> FlowToolsRun:
        """Get a run. Experiment: id > name (required unless run_id alone). Run: id > name > active run > most recent.

        A bare run ID needs no experiment (as in MlflowClient); if an experiment is also
        given, the run must belong to it.
        """
        if run_id is not None and experiment_id is None and experiment_name is None:
            return FlowToolsRun(super().get_run(run_id), client=self)
        experiment = self._resolve_experiment(experiment_id, experiment_name)
        return self._resolve_run(experiment, run_id=run_id, run_name=run_name)


    def find_runs(self, experiment_name: str | None = None, experiment_id: str | None = None, **kwargs):
        """Search for Mlflow runs within an experiment. Returns a list of FlowToolsRun objects.

        Named differently from MlflowClient.search_runs so the base method keeps its signature.

        Args:
            experiment_name (str | None): The name of the experiment. If None, experiment_id must be provided.
            experiment_id (str | None): The ID of the experiment. If None, experiment_name must be provided.
            **kwargs: Additional keyword arguments to pass to the underlying search_runs method.

        Returns:
            list[FlowToolsRun]: A list of FlowToolsRun objects matching the search criteria.
        """        
        experiment_id = self._resolve_experiment(experiment_id, experiment_name).experiment_id
        return self._search(experiment_id, **kwargs)

