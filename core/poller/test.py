from .launch.launch_reprocess import launch_reprocess


def main():
    configs = [
        "b70_8ms_avgteflon",
    ]

    launch_reprocess(configs, mode="early")


if __name__ == "__main__":
    main()
