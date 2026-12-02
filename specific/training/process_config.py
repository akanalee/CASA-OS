"""Default process parameters (training of the source-specific DRL scheduler)."""

GENERATION_CONFIG = {
    "optimization_objective": "target_thickness",
    "parameter_space": {
        "temperature": (400, 600),
        "pressure": (1, 10),
        "flow_rate": (10, 100),
        "time": (5, 20),
    },
    "exploration_schedule": {
        "phase_1": {"jobs_range": (0, 10), "param_variation": 0.25},
        "phase_2": {"jobs_range": (10, 50), "param_variation": 0.1},
        "phase_3": {"jobs_range": (50, 200), "param_variation": 0.05},
    },
    "learning_model": "gaussian_process",
    "seed": 42,
}
