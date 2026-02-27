class PCANotFitError(Exception):
    """Custom exception raised when PCA is used without being properly fitted."""

    def __init__(
        self,
        message="PCA has not been fitted yet. Please fit PCA before transforming data.",
    ):
        self.message = message
        super().__init__(self.message)


class NotEnoughDataError(Exception):
    """Custom exception raised when there is not enough data to perform an operation."""

    def __init__(
        self,
        message="Not enough data to perform the requested operation.",
    ):
        self.message = message
        super().__init__(self.message)
