from .extract_router import ExtractRouter


def main():
    batch = 90
    ex_router = ExtractRouter(batch)
    df_sexed = ex_router.extract()
    ex_router.count_value(df_sexed)
    ex_router.save(df_sexed)


if __name__ == "__main__":
    main()
