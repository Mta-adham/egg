from ...data_check.raster import check_raster_PT5D_batches

# from ...data_check.distribution import check_distribution_PT5D
from ...paths import set_env
import logging


set_env("fargate")

if __name__ == "__main__":
    logging.getLogger("core").setLevel(logging.DEBUG)

    for i in [
        74,
    ]:
        try:
            check_raster_PT5D_batches(i)
        except Exception as e:
            print(f"Error checking raster for batch {i}: {e}")

    print("Data check completed successfully.")
