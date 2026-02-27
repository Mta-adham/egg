import pandas as pd

df = pd.read_parquet("s3://omegga-testdata/tmp_data/b87-b90_cross_batch_acc.parquet")

df["Test Accuracy (%)"] = df["Test Accuracy"].apply(lambda x: f"{x:.2%}")

df = df.drop(columns=["Test Accuracy"])


print(df)
# print(
#     df.pivot(
#         index="Train Batch", columns="Test Batch", values="Test Accuracy (%)"
#     ).to_markdown()
# )

# # for test_batch, group in df.groupby("Test Batch"):
# #     print(group.to_markdown(index=False))
#     print()
