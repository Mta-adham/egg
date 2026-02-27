import logging

from ...configs import ConfigRouter
from ...paths import set_env
from ...time_series.processing.main import process_time_series, process_time_series_pl

logger = logging.getLogger(__name__)
logger_base = logging.getLogger("core")
logger_base.setLevel(logging.DEBUG)


set_env("fargate")

config_names = [
    # "b31_8ms_avgteflon",  # SANDY, EARLY
    # "b32_8ms_avgteflon",  # SANDY, EARLY
    # "b33_8ms_avgteflon",  # SANDY, EARLY
    # "b34_8ms_avgteflon",  # DKW, FULL
    # "b35_8ms_avgteflon",  # DKW, FULL
    # "b36_8ms_avgteflon",  # DKW, FULL
    # "b37_8ms_avgteflon",  # DKW, FULL
    # "b38_8ms_avgteflon",  # DKW, EARLY
    # "b40_8ms_avgteflon",  # DKW, FULL
    # "b41_8ms_avgteflon",  # DKW, FULL
    # "b42_8ms_DKW_avgteflon",  # DKW, FULL
    # "b42_8ms_LSL_CLASSIC_avgteflon",  # LSL, FULL
    # "b43_8ms_LSL_CLASSIC_zero_avgteflon",  # LSL, FULL
    # "b44_8ms_SANDY_zero_avgteflon",  # SANDY, FULL
    # "b47_8ms_avgteflon",  # SANDY, EARLY
    # "b48_8ms_avgteflon",  # SANDY, EARLY
    # "b49_8ms_avgteflon",  # SANDY, EARLY
    # "b50_8ms_avgteflon",  # DKW, EARLY
    # "b51_8ms_avgteflon",  # DKW, EARLY
    # "b54_8ms_combined_avgteflon",  # SANDY, EARLY
    # "b59_8ms_avgteflon",  # SANDY, EARLY
    # "b60_8ms_avgteflon",  # SANDY, EARLY
    # "b63_8ms_avgteflon",  # SANDY, EARLY
    # "b65_8ms_avgteflon",  # SANDY, FULL
    # "b66_8ms_avgteflon",  # VALO, FUL
    # "b67_8ms_avgteflon",  # VALO, FULL
    # "b68_8ms_avgteflon",  # DKW, FULL
    # "b70_8ms_avgteflon",  # DKW, FULL
    # "b71_8ms_avgteflon",  # SANDY, FULL
    # "b72_8ms_avgteflon",  # SANDY, FULL
    # "b73_8ms_avgteflon",  # LSL, FULL
    # "b74_8ms_avgteflon",  # DKW, FULL
    # "b75_8ms_avgteflon",  # LSL_CLASSIC, FULL
    # "b75_12ms_avgteflon",  # LSL_CLASSIC, FULL
    # "b76_8ms_avgteflon",  # DKW, FULL
    # "b77_8ms_avgteflon",  # Sandy, FULL
    # "b78_8ms_avgteflon",  # Sandy, FULL
    # "b79_8ms_avgteflon",  # Sandy, FULL
    # "b80_8ms_avgteflon",  # Sandy, FULL
    # "b81_8ms_avgteflon",  # DKW, FULL
    # "b82_8ms_avgteflon",  # DKW, FULL
    # "b83_8ms_avgteflon",  # DKW, FULL
    # "b84_8ms_avgteflon",  # DKW, FULL
    # "b87_30ms_avgteflon",  # Brown, FULL
    # "b87_59ms_avgteflon",  # Brown, FULL
    # "b87_148ms_avgteflon",  # Brown, FULL
    # "b87_223ms_avgteflon",  # Brown, FULL
    # "b88_30ms_avgteflon",  # Brown, FULL
    # "b89_30ms_avgteflon",  # Brown, FULL
    # "b88_59ms_avgteflon",  # Brown, FULL
    # "b89_59ms_avgteflon",  # Brown, FULL
    # "b90_30ms_avgteflon",
    # "b91_8ms_avgteflon",
    # "b87_30ms_long",
    # "b88_30ms_long",
    # "b89_30ms_long",
    # "b34_8ms_long",
    # "b34_12ms_long",
    # "b35_8ms_long",
    # "b65_8ms_long",
    # "b72_8ms_long",
    # "b75_8ms_long",
    # "b87_30ms_long",  # Brown, FULL
    # "b87_59ms_long",  # Brown, FULL
    # "b87_148ms_long",  # Brown, FULL
    # "b87_223ms_long",  # Brown, FULL
    # "b88_59ms_long",  # Brown, FULL
    # "b88_148ms_long",  # Brown, FULL
    # "b88_223ms_long",  # Brown, FULL
    # "b89_59ms_long",  # Brown, FULL
    # "b89_148ms_long",  # Brown, FULL
    # "b89_223ms_long",  # Brown, FULL
    "b90_30ms_long",  # Brown, FULL
    "b90_59ms_long",  # Brown, FULL
    "b90_148ms_long",  # Brown, FULL
    "b90_223ms_long",  # Brown, FULL
]


config_router = ConfigRouter()
for config_name in config_names:
    logger.info(f"Processing config: {config_name}")
    config = config_router.get_config(config_name)
    ds = process_time_series(config)
