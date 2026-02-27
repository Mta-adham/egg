"""New modularized time series processing pipeline."""


# Import the main function dynamically to avoid import issues during development
def process_time_series(config: dict):
    """Process time series data using the new modular pipeline."""
    from .main import process_time_series as _process_time_series

    return _process_time_series(config)


__all__ = ["process_time_series"]
