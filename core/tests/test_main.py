import unittest
from .. import time_series_processing, process
from .. import paths
import numpy as np
import pandas as pd
import argparse
import sys
import logging
import s3fs

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
parser = argparse.ArgumentParser(description="Test module")
parser.add_argument(
    "-r",
    "--reprocess",
    default=False,
    action="store_true",
    help="Re-do the time-series processing",
)
parser.add_argument(
    "-f",
    "--fargate",
    action="store_true",
    default=False,
    help="Use this flag if you run the container on Fargate",
)
args, unknown = parser.parse_known_args()


if args.fargate:
    paths.pathset = paths.pathdict["fargate"]
else:
    paths.pathset = paths.pathdict["local_docker"]


class TestMain(unittest.TestCase):
    def test_sexing_accuracy(self):
        # Reprocess all data used in this test first.
        source_configs = [
            "b26_LSL_FIXED",
            "b27_LSL_FIXED",
            "b26_LSL_FIXED_EXTRA_HEAD0",
            "b26_LSL_FIXED_EXTRA_HEAD1",
            "b27_LSL_FIXED_EXTRA_HEAD0",
            "b27_LSL_FIXED_EXTRA_HEAD1",
            "b28_LSL_FIXED_SINGLE_LENS",
            "b28_LSL_FIXED_DOUBLE_LENS",
        ]
        target_configs = ["b28_LSL_FIXED"]
        reprocess_arg = args.reprocess
        _ = time_series_processing.process(
            source_configs, target_configs, eval_flag=True, reprocess=reprocess_arg
        )
        # Then test without reprocessing
        test_configs = [
            # ([Source domains], [Target domain], expected_DomainAdaptation_accuracy, expected_WithoutDomainAdaptation_accuracy)
            (["b26_LSL_FIXED"], ["b27_LSL_FIXED"], 0.795620, 0.742092),
            (
                ["b26_LSL_FIXED_EXTRA_HEAD0"],
                ["b27_LSL_FIXED_EXTRA_HEAD0"],
                0.750436,
                0.727749,
            ),
            (
                ["b26_LSL_FIXED_EXTRA_HEAD1"],
                ["b27_LSL_FIXED_EXTRA_HEAD1"],
                0.758721,
                0.754360,
            ),
            (
                ["b26_LSL_FIXED_EXTRA_HEAD0", "b26_LSL_FIXED_EXTRA_HEAD1"],
                ["b27_LSL_FIXED_EXTRA_HEAD1"],
                0.754360,
                0.741279,
            ),
            (["b27_LSL_FIXED"], ["b28_LSL_FIXED"], 0.706596, 0.570887),
            (["b26_LSL_FIXED", "b27_LSL_FIXED"], ["b28_LSL_FIXED"], 0.764215, 0.522365),
            (
                ["b26_LSL_FIXED_EXTRA_HEAD1", "b27_LSL_FIXED_EXTRA_HEAD1"],
                ["b28_LSL_FIXED_DOUBLE_LENS"],
                0.759924,
                0.707940,
            ),
            (
                ["b26_LSL_FIXED_EXTRA_HEAD1", "b27_LSL_FIXED_EXTRA_HEAD1"],
                ["b28_LSL_FIXED_SINGLE_LENS"],
                0.719968,
                0.707792,
            ),
            (
                [
                    "b26_LSL_FIXED_EXTRA_HEAD0",
                    "b26_LSL_FIXED_EXTRA_HEAD1",
                    "b27_LSL_FIXED_EXTRA_HEAD0",
                    "b27_LSL_FIXED_EXTRA_HEAD1",
                ],
                ["b28_LSL_FIXED_DOUBLE_LENS"],
                0.768431,
                0.717391,
            ),
            (
                [
                    "b26_LSL_FIXED",
                    "b27_LSL_FIXED",
                    "b26_LSL_FIXED_EXTRA_HEAD0",
                    "b26_LSL_FIXED_EXTRA_HEAD1",
                    "b27_LSL_FIXED_EXTRA_HEAD0",
                    "b27_LSL_FIXED_EXTRA_HEAD1",
                ],
                ["b28_LSL_FIXED_DOUBLE_LENS"],
                0.760870,
                0.701323,
            ),
            (
                [
                    "b26_LSL_FIXED",
                    "b27_LSL_FIXED",
                    "b26_LSL_FIXED_EXTRA_HEAD0",
                    "b26_LSL_FIXED_EXTRA_HEAD1",
                    "b27_LSL_FIXED_EXTRA_HEAD0",
                    "b27_LSL_FIXED_EXTRA_HEAD1",
                ],
                ["b28_LSL_FIXED"],
                0.756634,
                0.673237,
            ),
        ]
        res_list = []

        for adapt in [True, False]:
            all_expected_accs = []
            all_current_accs = []
            for (
                source_configs,
                target_configs,
                expected_DA_accuracy,
                expected_NoDA_accuracy,
            ) in test_configs:
                logger.info(
                    f"Source: {source_configs}, Target: {target_configs}, adapt: {adapt}"
                )

                expected_acc = expected_DA_accuracy if adapt else expected_NoDA_accuracy

                _, eval_res = process(
                    source_configs,
                    target_configs,
                    eval_flag=True,
                    predict_target="sex",
                    reprocess=False,
                    adapt=adapt,
                )
                current_acc = eval_res["test"]["accuracy"]

                all_expected_accs.append(expected_acc)
                all_current_accs.append(current_acc)
                logger.info(
                    f"Expected acc: {expected_acc:0.6f}, Current acc: {current_acc:0.6f}"
                )
                res_list.append(
                    {
                        "source_domains": "_".join(source_configs),
                        "target_domain": target_configs[0],
                        "adapt": adapt,
                        "expected_accuracy": expected_acc,
                        "current_accuracy": current_acc,
                    }
                )

            all_expected_accs = np.array(all_expected_accs)
            all_current_accs = np.array(all_current_accs)
            acc_df = pd.DataFrame(
                {"Expected": all_expected_accs, "Current": all_current_accs}
            )
            logger.info("\n" + str(acc_df))
            mean_diff = np.mean(acc_df["Current"] - acc_df["Expected"])
            logger.info(f"Mean acc diff: {mean_diff:0.6f}")
            self.assertTrue(mean_diff > -0.005)  # max 0.5% decrease in accuracy

        dfres = pd.DataFrame(res_list)
        logger.info(f"Accuracy results\n{dfres}")
        save_csv_pth = "./AccuracyTest_ModeSex.csv"
        logger.info(f"Saving accuracy test results to {save_csv_pth}")
        dfres.to_csv(save_csv_pth, index=False)
        push_csv_pth = str(
            paths.pathset["ACCURACY_TEST_RESULT_DIR"] / "AccuracyTest_ModeSex.csv"
        )
        logger.info(f"Pusing accuracy test results: {push_csv_pth}")
        fs = s3fs.S3FileSystem()
        fs.put(save_csv_pth, push_csv_pth)

    # def test_unfert_then_sexing_accuracy(self):

    #     # Reprocess all data used in this test first.
    #     source_configs = [
    #         "b26_LSL_FIXED",
    #         "b27_LSL_FIXED",
    #         "b26_LSL_FIXED_EXTRA_HEAD0",
    #         "b26_LSL_FIXED_EXTRA_HEAD1",
    #         "b27_LSL_FIXED_EXTRA_HEAD0",
    #         "b27_LSL_FIXED_EXTRA_HEAD1",
    #         "b28_LSL_FIXED_SINGLE_LENS",
    #         "b28_LSL_FIXED_DOUBLE_LENS",
    #     ]
    #     target_configs = ["b28_LSL_FIXED"]
    #     reprocess_arg = args.reprocess
    #     _ = time_series_processing.process(
    #         source_configs, target_configs, eval_flag=True, reprocess=reprocess_arg
    #     )

    #     # Then test without reprocessing
    #     test_configs = [
    #         # ([Source domains], [Target domain], expected_DomainAdaptation_accuracy, expected_WithoutDomainAdaptation_accuracy)
    #         (["b26_LSL_FIXED"], ["b27_LSL_FIXED"], 0.795620, 0.742092),
    #         (
    #             ["b26_LSL_FIXED_EXTRA_HEAD0"],
    #             ["b27_LSL_FIXED_EXTRA_HEAD0"],
    #             0.752182,
    #             0.727749,
    #         ),
    #         (
    #             ["b26_LSL_FIXED_EXTRA_HEAD1"],
    #             ["b27_LSL_FIXED_EXTRA_HEAD1"],
    #             0.774052,
    #             0.756560,
    #         ),
    #         (
    #             ["b26_LSL_FIXED_EXTRA_HEAD0", "b26_LSL_FIXED_EXTRA_HEAD1"],
    #             ["b27_LSL_FIXED_EXTRA_HEAD1"],
    #             0.758017,
    #             0.743440,
    #         ),
    #         (["b27_LSL_FIXED"], ["b28_LSL_FIXED"], 0.688400, 0.570887),
    #         (["b26_LSL_FIXED", "b27_LSL_FIXED"], ["b28_LSL_FIXED"], 0.747536, 0.522365),
    #         (
    #             ["b26_LSL_FIXED_EXTRA_HEAD1", "b27_LSL_FIXED_EXTRA_HEAD1"],
    #             ["b28_LSL_FIXED_DOUBLE_LENS"],
    #             0.753308,
    #             0.707940,
    #         ),
    #         (
    #             ["b26_LSL_FIXED_EXTRA_HEAD1", "b27_LSL_FIXED_EXTRA_HEAD1"],
    #             ["b28_LSL_FIXED_SINGLE_LENS"],
    #             0.699675,
    #             0.707792,
    #         ),
    #         (
    #             [
    #                 "b26_LSL_FIXED_EXTRA_HEAD0",
    #                 "b26_LSL_FIXED_EXTRA_HEAD1",
    #                 "b27_LSL_FIXED_EXTRA_HEAD0",
    #                 "b27_LSL_FIXED_EXTRA_HEAD1",
    #             ],
    #             ["b28_LSL_FIXED_DOUBLE_LENS"],
    #             0.771267,
    #             0.717391,
    #         ),
    #         (
    #             [
    #                 "b26_LSL_FIXED",
    #                 "b27_LSL_FIXED",
    #                 "b26_LSL_FIXED_EXTRA_HEAD0",
    #                 "b26_LSL_FIXED_EXTRA_HEAD1",
    #                 "b27_LSL_FIXED_EXTRA_HEAD0",
    #                 "b27_LSL_FIXED_EXTRA_HEAD1",
    #             ],
    #             ["b28_LSL_FIXED_DOUBLE_LENS"],
    #             0.760643,
    #             0.701041,
    #         ),
    #         (
    #             [
    #                 "b26_LSL_FIXED",
    #                 "b27_LSL_FIXED",
    #                 "b26_LSL_FIXED_EXTRA_HEAD0",
    #                 "b26_LSL_FIXED_EXTRA_HEAD1",
    #                 "b27_LSL_FIXED_EXTRA_HEAD0",
    #                 "b27_LSL_FIXED_EXTRA_HEAD1",
    #             ],
    #             ["b28_LSL_FIXED"],
    #             0.757392,
    #             0.673237,
    #         ),
    #     ]

    #     for adapt in [True, False]:
    #         all_expected_accs = []
    #         all_current_accs = []
    #         for (
    #             source_configs,
    #             target_configs,
    #             expected_DA_accuracy,
    #             expected_NoDA_accuracy,
    #         ) in test_configs:
    #             logger.info(
    #                 f"Source: {source_configs}, Target: {target_configs}, adapt: {adapt}"
    #             )

    #             expected_acc = expected_DA_accuracy if adapt else expected_NoDA_accuracy

    #             _, eval_res = process(
    #                 source_configs,
    #                 target_configs,
    #                 eval_flag=True,
    #                 predict_target="unfert_then_sex",
    #                 reprocess=False,
    #                 adapt=adapt,
    #             )
    #             current_acc = eval_res["test"]['sex']["accuracy"]

    #             all_expected_accs.append(expected_acc)
    #             all_current_accs.append(current_acc)
    #             logger.info(
    #                 f"Expected acc: {expected_acc:0.6f}, Current acc: {current_acc:0.6f}"
    #             )

    #         all_expected_accs = np.array(all_expected_accs)
    #         all_current_accs = np.array(all_current_accs)
    #         acc_df = pd.DataFrame(
    #             {"Expected": all_expected_accs, "Current": all_current_accs}
    #         )
    #         logger.info("\n" + str(acc_df))
    #         mean_diff = np.mean(acc_df["Current"] - acc_df["Expected"])
    #         logger.info(f"Mean acc diff: {mean_diff:0.6f}")
    #         self.assertTrue(mean_diff > -0.005)  # max 0.5% decrease in accuracy


if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + unknown

    unittest.main()
