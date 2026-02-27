from hydra import compose, initialize
from ...aws.submit.submitter import SubmitterConfig, Submitter
from hydra.core.global_hydra import GlobalHydra


def launch_train_embed_model(
    deploy_target_batch,
    chkpt_path,
    existing_source_configs: list[str],
    target_config_name: str,
):
    if target_config_name not in existing_source_configs:
        existing_source_configs.append(target_config_name)

    target_configs = [target_config_name]

    GlobalHydra.instance().clear()

    with initialize(config_path="../../conf", version_base=None):
        # Load the specific config you need
        cfg = compose(
            config_name="config", overrides=["submitter=gpu", "submitter/task=train"]
        )
        cfg.submitter.task.task_name = "Embedding_Model_Fine-tuning"
        cfg.submitter.push = False
        cfg.submitter.follow_log = False
        cfg.submitter.task.command = [
            "-u",
            "-m",
            "core.DL.train",
            "trainer=patchy_embed_finetune",
            "lobo=false",
            f"trainer.model.load_pretrained_path={chkpt_path}",
            "trainer.model.load_pretrained_path_type=wandb",
            "trainer.model.model_kwargs.lr=1e-4",
            "trainer.model.model_kwargs.lr_epoch_step=20",
            f"trainer.data_module.data_module_kwargs.source_configs={existing_source_configs}",
            f"trainer.data_module.data_module_kwargs.target_configs={target_configs}",
            f"trainer.logger.extra_configs.deploy_target_batch={deploy_target_batch}",
            "trainer.lit_trainer.max_epochs=100",
        ]

        config = SubmitterConfig.instantiate_config(cfg.submitter)

        submitter = Submitter(config)
        response = submitter.run()
    # print(response)
    try:
        taskArn = response["tasks"][0]["taskArn"]
        msg = f'✅ Successfully launched task "Embedding model fine-tuning". Task ARN: {taskArn}. Please wait for the next update.'
    except Exception as e:
        taskArn = "N/A"
        msg = f'❌ Failed to launch task "Embedding model fine-tuning". Error: {e}. Please investigate.'
    return msg
