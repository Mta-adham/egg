"""Batch-specific fixes and corrections using Polars LazyFrame.

This module provides Polars LazyFrame equivalents of the pandas-based batch fixes
in batch_fixes.py. All functions are drop-in replacements that operate on
pl.LazyFrame objects instead of pd.DataFrame objects.

Usage Examples:
    >>> import polars as pl
    >>> from batch_fixes_pl import batch_50_fix_pl, BatchFixManagerPl

    # Individual fix functions
    >>> lf = pl.LazyFrame({"trolley": [15, 18, 20], "inc_seconds": [1000, 2000, 3000]})
    >>> lf_fixed = batch_50_fix_pl(lf)
    >>> result = lf_fixed.collect()

    # Using the manager class
    >>> manager = BatchFixManagerPl()
    >>> lf_fixed = manager.apply_fixes(lf, batch=50)
    >>> result = lf_fixed.collect()

All functions maintain lazy evaluation until .collect() is called, enabling
efficient query optimization and memory usage.
"""

import logging

import polars as pl

logger = logging.getLogger(__name__)


def batch_50_fix_pl(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Polars LazyFrame version of batch_50_fix.
    Removes trolley 18 and shifts inc_seconds by 3 days.
    """
    logger.debug(
        "batch_50_fix_pl: Removing trolley 18 and shift inc_seconds by 3 days."
    )

    # Remove trolley 18 and shift inc_seconds by 3 days
    lf_out = lf.filter(pl.col("trolley") != 18).with_columns(
        pl.col("inc_seconds") + (3 * 60 * 60 * 24)
    )

    return lf_out


def batch_51_fix_pl(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Polars LazyFrame version of batch_51_fix.
    Shifts inc_seconds by 3 days.
    """
    logger.debug("batch_51_fix_pl: Shift inc_seconds by 3 days.")

    lf_out = lf.with_columns(pl.col("inc_seconds") + (3 * 60 * 60 * 24))

    return lf_out


def batch_67_fix_pl(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Polars LazyFrame version of batch_67_fix.
    Uses only robot_serial_number="one-000001".
    """
    logger.debug(
        "batch_67_fix_pl: Applying batch 67 fix: Using only robot_serial_number=one-000001."
    )

    lf_out = lf.filter(pl.col("robot_serial_number") == "one-000001")

    return lf_out


def batch_68_fix_pl(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Polars LazyFrame version of batch_68_fix.
    Applies tray mapping based on trolley and cycle conditions.
    """
    logger.debug(
        "batch_68_fix_pl: Applying mapping of between tray_ids and between tray_ids and trolley."
    )

    # Tray mappings for trolleys 1-5
    tray_map = {
        366: 253,
        344: 254,
        308: 279,
        249: 264,
        30: 250,
        301: 362,
        256: 265,
        149: 351,
        128: 274,
        261: 354,
        305: 98,
        248: 115,
        303: 381,
        238: 300,
        227: 378,
        289: 318,
        150: 332,
        252: 324,
        27: 376,
        14: 371,
        92: 375,
        57: 142,
        341: 156,
        64: 60,
        70: 245,
        180: 231,
        82: 83,
        85: 148,
        177: 374,
        367: 267,
        368: 123,
        340: 109,
        342: 377,
        299: 302,
        25: 120,
    }

    # Tray mappings for trolleys 6-10 (flipped incorrectly)
    tray_flip_mapping = {
        300: 134,
        375: 327,
        83: 323,
        302: 320,
        265: 133,
        142: 329,
        374: 356,
        254: 278,
        253: 262,
        351: 365,
        378: 178,
        362: 241,
        381: 242,
        371: 257,
        376: 124,
        231: 169,
        377: 321,
        250: 315,
        115: 121,
        324: 296,
        245: 239,
        109: 322,
        123: 243,
        264: 106,
        98: 88,
        354: 335,
        332: 22,
        60: 360,
        267: 334,
        279: 173,
        274: 364,
        318: 219,
        156: 330,
        148: 319,
        120: 317,
    }

    # Apply mappings based on conditions
    lf_out = lf.with_columns(
        pl.when((pl.col("cycle_id") <= 78) & (pl.col("trolley") <= 5))
        .then(pl.col("tray_id").replace_strict(tray_map, default=pl.col("tray_id")))
        .when((pl.col("cycle_id") <= 78) & (pl.col("trolley") > 5))
        .then(
            pl.col("tray_id").replace_strict(
                tray_flip_mapping, default=pl.col("tray_id")
            )
        )
        .otherwise(pl.col("tray_id"))
        .alias("tray_id")
    )

    return lf_out


class BatchFixManagerPl:
    """Manages batch-specific fixes and corrections using Polars LazyFrame."""

    def apply_fixes(self, lf: pl.LazyFrame, batch: int) -> pl.LazyFrame:
        """Apply batch-specific fixes to the LazyFrame."""

        logger.debug(f"{self.__class__.__name__}: Applying fixes for batch {batch}")

        if batch == 67:
            lf = batch_67_fix_pl(lf)
        elif batch == 68:
            lf = batch_68_fix_pl(lf)
        elif batch == 50:
            lf = batch_50_fix_pl(lf)
        elif batch == 51:
            lf = batch_51_fix_pl(lf)

        return lf


# Test functions
def create_test_data_batch_50():
    """Create test data for batch 50 fix."""
    return pl.LazyFrame(
        {
            "trolley": [15, 18, 20, 18, 12],
            "inc_seconds": [1000, 2000, 3000, 4000, 5000],
            "tray_id": [100, 200, 300, 400, 500],
            "other_col": ["a", "b", "c", "d", "e"],
        }
    )


def create_test_data_batch_51():
    """Create test data for batch 51 fix."""
    return pl.LazyFrame(
        {
            "trolley": [15, 20, 12],
            "inc_seconds": [1000, 2000, 3000],
            "tray_id": [100, 200, 300],
            "other_col": ["a", "b", "c"],
        }
    )


def create_test_data_batch_67():
    """Create test data for batch 67 fix."""
    return pl.LazyFrame(
        {
            "robot_serial_number": [
                "000000",
                "one-000001",
                "000000",
                "one-000001",
                "other-001",
            ],
            "trolley": [15, 20, 12, 25, 30],
            "inc_seconds": [1000, 2000, 3000, 4000, 5000],
            "other_col": ["a", "b", "c", "d", "e"],
        }
    )


def create_test_data_batch_68():
    """Create test data for batch 68 fix."""
    return pl.LazyFrame(
        {
            "cycle_id": [50, 60, 78, 80, 70, 75],
            "trolley": [3, 7, 4, 2, 8, 1],
            "tray_id": [366, 300, 344, 308, 375, 249],  # Values that should be mapped
            "other_col": ["a", "b", "c", "d", "e", "f"],
        }
    )


def test_batch_fixes():
    """Test all batch fix functions."""
    print("Testing Polars batch fixes...")

    # Test batch 50 fix
    print("\n=== Testing batch_50_fix_pl ===")
    lf_test_50 = create_test_data_batch_50()
    print("Original data:")
    print(lf_test_50.collect())

    lf_fixed_50 = batch_50_fix_pl(lf_test_50)
    print("After batch_50_fix_pl:")
    result_50 = lf_fixed_50.collect()
    print(result_50)

    # Verify trolley 18 is removed
    assert 18 not in result_50["trolley"].to_list(), "Trolley 18 should be removed"
    # Verify inc_seconds is shifted by 3 days (259200 seconds)
    original_inc_seconds = (
        lf_test_50.filter(pl.col("trolley") != 18)
        .select("inc_seconds")
        .collect()["inc_seconds"]
        .to_list()
    )
    fixed_inc_seconds = result_50["inc_seconds"].to_list()
    for orig, fixed in zip(original_inc_seconds, fixed_inc_seconds):
        assert fixed == orig + 259200, (
            f"inc_seconds should be shifted by 3 days: {orig} -> {fixed}"
        )
    print("✓ batch_50_fix_pl passed")

    # Test batch 51 fix
    print("\n=== Testing batch_51_fix_pl ===")
    lf_test_51 = create_test_data_batch_51()
    print("Original data:")
    print(lf_test_51.collect())

    lf_fixed_51 = batch_51_fix_pl(lf_test_51)
    print("After batch_51_fix_pl:")
    result_51 = lf_fixed_51.collect()
    print(result_51)

    # Verify inc_seconds is shifted by 3 days
    original_inc_seconds = (
        lf_test_51.select("inc_seconds").collect()["inc_seconds"].to_list()
    )
    fixed_inc_seconds = result_51["inc_seconds"].to_list()
    for orig, fixed in zip(original_inc_seconds, fixed_inc_seconds):
        assert fixed == orig + 259200, (
            f"inc_seconds should be shifted by 3 days: {orig} -> {fixed}"
        )
    print("✓ batch_51_fix_pl passed")

    # Test batch 67 fix
    print("\n=== Testing batch_67_fix_pl ===")
    lf_test_67 = create_test_data_batch_67()
    print("Original data:")
    print(lf_test_67.collect())

    lf_fixed_67 = batch_67_fix_pl(lf_test_67)
    print("After batch_67_fix_pl:")
    result_67 = lf_fixed_67.collect()
    print(result_67)

    # Verify only "one-000001" remains
    robot_serials = result_67["robot_serial_number"].to_list()
    assert all(rs == "one-000001" for rs in robot_serials), (
        "Only 'one-000001' should remain"
    )
    print("✓ batch_67_fix_pl passed")

    # Test batch 68 fix
    print("\n=== Testing batch_68_fix_pl ===")
    lf_test_68 = create_test_data_batch_68()
    print("Original data:")
    print(lf_test_68.collect())

    lf_fixed_68 = batch_68_fix_pl(lf_test_68)
    print("After batch_68_fix_pl:")
    result_68 = lf_fixed_68.collect()
    print(result_68)

    # Verify specific mappings
    # Row 0: cycle_id=50, trolley=3, tray_id=366 -> should become 253
    # Row 1: cycle_id=60, trolley=7, tray_id=300 -> should become 134 (flip mapping)
    # Row 2: cycle_id=78, trolley=4, tray_id=344 -> should become 254
    # Row 3: cycle_id=80, trolley=2, tray_id=308 -> should remain 308 (cycle_id > 78)
    expected_tray_ids = [253, 134, 254, 308, 327, 264]  # Based on mappings
    actual_tray_ids = result_68["tray_id"].to_list()
    assert actual_tray_ids == expected_tray_ids, (
        f"Tray ID mappings incorrect: expected {expected_tray_ids}, got {actual_tray_ids}"
    )
    print("✓ batch_68_fix_pl passed")

    # Test BatchFixManagerPl
    print("\n=== Testing BatchFixManagerPl ===")
    manager = BatchFixManagerPl()

    # Test with batch 67
    lf_manager_test = create_test_data_batch_67()
    lf_manager_result = manager.apply_fixes(lf_manager_test, 67)
    manager_result = lf_manager_result.collect()
    robot_serials = manager_result["robot_serial_number"].to_list()
    assert all(rs == "one-000001" for rs in robot_serials), (
        "BatchFixManagerPl failed for batch 67"
    )
    print("✓ BatchFixManagerPl passed for batch 67")

    # Test with batch not in the list (should return unchanged)
    lf_manager_test_99 = create_test_data_batch_67()
    lf_manager_result_99 = manager.apply_fixes(lf_manager_test_99, 99)
    manager_result_99 = lf_manager_result_99.collect()
    original_result = lf_manager_test_99.collect()
    assert manager_result_99.equals(original_result), (
        "BatchFixManagerPl should return unchanged for unknown batch"
    )
    print("✓ BatchFixManagerPl passed for unknown batch")

    print("\n🎉 All tests passed! Polars batch fixes are working correctly.")


if __name__ == "__main__":
    test_batch_fixes()
