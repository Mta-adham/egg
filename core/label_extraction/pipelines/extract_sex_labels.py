from ..extract.extract_router import ExtractRouter


def extract_sex_labels(batch: int, push: bool) -> None:
    ex_router = ExtractRouter(batch)
    df_sexed = ex_router.extract()
    ex_router.count_value(df_sexed)
    if push:
        ex_router.save(df_sexed)
