import polars as pl


def construct_meta_infos(df_count: pl.DataFrame) -> dict:
    df_filter_egg_nums = df_count.select(pl.col(pl.Boolean)).sum()
    meta_info = {
        "egg_ids": df_count["egg_id"].to_list(),
        "trolley": df_count["trolley"].to_list(),
        "N_eggs": len(df_count),
    }
    filter_results = {
        col: df_filter_egg_nums[col].item() for col in df_filter_egg_nums.columns
    }
    meta_info["filter_results"] = filter_results

    return meta_info
