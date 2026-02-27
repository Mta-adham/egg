# from datetime import datetime
import pandas as pd
from .gdrive import load_pre_incubation_measurements


def col_to_number(col_str):
    """
    Converts Excel-style column letters (A-Z, AA-ZZ, etc.) to a number.
    A=1, B=2, ..., Z=26, AA=27, AB=28, ..., ZZ=702, etc.
    """
    col_str = col_str.upper()
    num = 0
    for c in col_str:
        num = num * 26 + (ord(c) - ord("A") + 1)
    return num


egg_infos = {
    "26": ("1FKoY3I0ndQ3fyaF7lSK_V5UplQAeqYSZlUXqSN5FqLs", "Calculated-Batch26"),
    "27": ("18B5cQnsLfkp1R-gvbEL5WIt16zmkVF1Dz4kVV3an8BU", "Calculated-Batch27"),
    "23": ("1YkHIbhvEL99d14t7eCo2HsLBEdVPvE7Sb1oV_Blcz5c", "Calculated-Batch23"),
    # b28 google sheet is extrapolated from batch 27. Please confirm the correctness of the positions
    "28": ("1dpkxNrS9ErBTBrYtCOtvBm7AAEjpzUX-ML_lR4UHp50", "Calculated-Batch28"),
}

sexing_results = {
    22: ("1AmF0k0tEroWAF6SenSNDdpszb9clPnp2eSAofEkhFIc", "Sexing_Batch_22"),
    23: ("1AmF0k0tEroWAF6SenSNDdpszb9clPnp2eSAofEkhFIc", "Sexing_Batch_23"),
    24: ("1AmF0k0tEroWAF6SenSNDdpszb9clPnp2eSAofEkhFIc", "Sexing_Batch_24"),
    25: ("1JOAPqFU1CYEM4-pwI_TFqDFa_largm1cvfEuf_OzuoM", "Sexing_Batch_25"),
    26: ("1qDXoIrUQ2TczeXwCg1JyeG21swnwLqYkx3RSKkL8Z-Y", "Sexing_Batch_26"),
    27: ("1tP-aSzXxdgHE9YqWDMA_0UF2FARfnmDUo-FDFgnkgyQ", "Sexing_Batch_27"),
    # NOTE: We are using Hoi's copy of the b28 Google Sheet. Please change to the prime Google Sheet once it is available.
    # 28: ("16k_Zg_RwFR0fOxfKXcRVER3BfnN0AL_XtI9UJOdamVs", "Sexing_Batch_XX"),
    28: ("1C41VOw14I2BlgQ8RpO2itrxtndOcUElsnukWM5Mv8b8", "Sexing_Batch_XX"),
}

inc_start = {
    28: pd.to_datetime("2024-10-07 08:10:00", utc=False),
    27: pd.to_datetime("2024-08-05 08:42:00", utc=False),
    26: pd.to_datetime("2024-07-22 07:30:00", utc=False),
    23: pd.to_datetime("2024-03-11 07:00:00", utc=False),
    22: pd.to_datetime("2024-03-06 10:00:00", utc=False),
}


rename_dict = {
    26: {
        "Egg Number Chicks!": "egg_number",
        "Tray Nr. ": "tray_id",
        "Female ♀ ": "female",
        "Male ♂ ": "male",
        "Unsure ? ": "unsure",
        "Unhealthy ": "unhealthy",
        "Stuck Eggs!": "stuck",
        "Early Dead ": "early_dead",
        "Late Dead ": "late_dead",
        "Unfertilized X": "unfertilized",
        "Indefinable ?": "indefinable",
        "Additional notes ": "notes",
        "Validity check ": "valid_check",
        "Alive ": "alive",
        "Sex ": "sex",
        "Outcome ": "outcome",
        "Type ": "type",
    },
    27: {
        "Egg Number Chicks!": "egg_number",
        "Tray Nr. ": "tray_id",
        "Female ♀ ": "female",
        "Male ♂ ": "male",
        "Unsure ? ": "unsure",
        "Unhealthy ": "unhealthy",
        "Stuck Eggs!": "stuck",
        "Early Dead ": "early_dead",
        "Late Dead ": "late_dead",
        "Unfertilized ": "unfertilized",
        "Indefinable ?": "indefinable",
        "Additional notes ": "notes",
        "Validity check ": "valid_check",
        "Alive ": "alive",
        "Sex ": "sex",
        "Outcome ": "outcome",
        "Type ": "type",
    },
    28: {
        "Egg Number Einummer ": "egg_number",
        "Tray Nr. Horde ": "tray_id",
        "Female ♀ Weiblich ": "female",
        "Male ♂ Männlich ": "male",
        "Unsure ? ": "unsure",
        "Unhealthy Krank ": "unhealthy",
        "Stuck Stecken-\nbleiber Eggs": "stuck",
        "Early Dead Früh abgestorben ": "early_dead",
        "Late Dead Spät abgestorben ": "late_dead",
        "Unfertilized Leer ": "unfertilized",
        "Not definable Nicht definierbar ": "indefinable",
        "Additional notes Zusätzliche Notizen ": "notes",
        "Validity check Gültigkeits\ncheck ": "valid_check",
        "Alive ": "alive",
        "Sexed ": "sex",
        "Outcome ": "outcome",
        "Egg Type Rasse ": "type",
    },
}


def load_sexing_df(batch):
    df = load_pre_incubation_measurements(*sexing_results[batch], header=0)

    df_out = df.rename(columns=rename_dict[batch])
    return df_out
