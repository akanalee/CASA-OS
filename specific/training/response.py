"""Parameters of the simulated experiments as they are generated (training of the source-specific DRL scheduler)."""

import numpy as np
from typing import Dict
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.gaussian_process.kernels import ConstantKernel


class ParameterGenerator:

    def __init__(self, config: Dict):
        self.config = config
        self.reset()
        self.history = []
        self.best_params = None
        self.best_quality = -np.inf
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
        self.gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=10, alpha=1e-06, normalize_y=True
        )
        self.param_bounds = config["parameter_space"]
        self.exploration_schedule = config["exploration_schedule"]
        self.job_counter = 0
        self.rng = np.random.RandomState(None)

    def reset(self):
        self.history = []
        self.best_params = None
        self.best_quality = -np.inf
        self.job_counter = 0
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
        self.gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=10, alpha=1e-06, normalize_y=True
        )
        self.rng = np.random.RandomState(None)

    def generate_next_job_params(self) -> Dict:
        self.job_counter += 1
        phase = self._get_current_phase()
        variation = phase["param_variation"]
        if len(self.history) < 5:
            params = self._sample_random_params()
        else:
            params = self._sample_gp_guided_params(variation)
        processing_time = self._params_to_processing_time(params)
        return {
            "S4_processing_time": processing_time,
            "temperature": params["temperature"],
            "pressure": params["pressure"],
            "flow_rate": params["flow_rate"],
            "job_id": self.job_counter,
        }

    def _get_current_phase(self) -> Dict:
        for phase_name, phase_config in self.exploration_schedule.items():
            (start, end) = phase_config["jobs_range"]
            if start <= self.job_counter < end:
                return phase_config
        return list(self.exploration_schedule.values())[-1]

    def _sample_random_params(self) -> Dict:
        return {
            "temperature": np.random.uniform(*self.param_bounds["temperature"]),
            "pressure": np.random.uniform(*self.param_bounds["pressure"]),
            "flow_rate": np.random.uniform(*self.param_bounds["flow_rate"]),
        }

    def _sample_gp_guided_params(self, variation: float) -> Dict:
        if self.best_params is None:
            return self._sample_random_params()
        params = {}
        for key in ["temperature", "pressure", "flow_rate"]:
            (lower, upper) = self.param_bounds[key]
            best_val = self.best_params[key]
            range_size = (upper - lower) * variation
            new_val = np.random.normal(best_val, range_size / 3)
            new_val = np.clip(new_val, lower, upper)
            params[key] = new_val
        return params

    def _params_to_processing_time(self, params: Dict) -> float:
        temp_factor = 1.0 - (params["temperature"] - 400) / (600 - 400) * 0.3
        pressure_factor = 1.0 + 0.2 * abs(params["pressure"] - 5.5) / 4.5
        flow_factor = 1.0 - (params["flow_rate"] - 10) / (100 - 10) * 0.2
        noise = self.rng.normal(0, 0.1)
        processing_time = 11.0 * temp_factor * pressure_factor * flow_factor * (1 + noise)
        return np.clip(processing_time, 10.0, 17.0)
