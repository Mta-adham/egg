import pandas as pd

from ..batch_fix import BatchFixRouter
from ..sheets.merged_results import MergedResults
from .sex_label_converter import SexLabelConverter


class ExtractRouter:
    def __init__(self, batch: int):
        self.batch = batch
        print(f"Initializing ExtractRouter for batch {self.batch}")

    def extract(self) -> pd.DataFrame:
        df_mr = MergedResults(batch=self.batch).get_table()
        real_unfert = self.batch in [31, 32, 33]
        slc = SexLabelConverter(batch=self.batch, input_table=df_mr)
        df_sexed = slc.convert(real_unfert=real_unfert)

        bfr = BatchFixRouter(batch=self.batch)
        df_sexed = bfr.fix(df_sexed)

        return df_sexed

    def count_value(self, df_sexed: pd.DataFrame) -> None:
        print(
            f"Sex annotation counts:\n{df_sexed['sex_annotation'].value_counts(dropna=False)}"
        )
        print(f"Sex value counts:\n{df_sexed['sex'].value_counts(dropna=False)}")

    def save(self, df_sexed: pd.DataFrame) -> None:
        save_pth = f"s3://omegga-sexed-data/sex_labels/batch{self.batch}_labels.csv"
        print(f"Saving sexed labels to {save_pth}")
        df_sexed.to_csv(save_pth, index=False)
