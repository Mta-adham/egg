# Eggseer

## Credentials

Put your AWS credentials in the host directory `~/.aws/`, which will be mounted to `/root/.aws/` by the devcontainer.

## Environment Variables

Please have the following environment variables ready, or specify them in `core/env/.env` (do not commit/upload this file to the repo).

```
# core/env/.env
WANDB_API_KEY="..."
TEST_CHANNEL_ID="..."
CHANNEL_ID="..."
SLACK_TOKEN="..."

```

The values specified here will be submitted together to AWS ECS as environment variables for the task. Please see `core.env.__init__.ENV_DICT`



## Entrypoints

### Main Submission System

```bash
# Submit tasks to AWS
python submit.py submitter/task=<task_name> [options]

# Example: Submit prediction pipeline - with optional argument to disable pushing.
python submit.py submitter/task=prediction_pipeline submitter.push=false

# Example: Submit model training task
python submit.py submitter=gpu submitter/task=train

# Example: Submit task for reprocessing time-series data
python submit.py submitter=base submitter/task=reprocess_rnn

```
Configuration files located in `core/conf/submitter/task/`

### Pipeline Scripts

```bash
# Run pipeline scripts directly
python -m core.prediction.prediction_pipeline

```


## ML Workflows

### Training

1. Reprocess time-series data if needed
```bash

$ python submit.py submitter=base submitter/task=reprocess_rnn
```

2. Enter the parameters in the following three files.

    - For Daniel model, `core/conf/DL/trainer/daniel.yaml`
    - For Patchy embedding `core/conf/DL/trainer/patchy.yaml` and Patchy sexing `core/conf/DL/trainer/bvae.yaml`
    - For task submission command `core/conf/submitter/task/train.yaml`


3. Run the command below to submit model training task. The model will be automatically logged in WandB.

```bash
$ python submit.py submitter=gpu submitter/task=train

```

### Inference

1. Define time-series configs in `core/configs` for the new batch. We use b85 below as an example.

    - `core/configs/b85/default.yaml`
    - `core/configs/b85/b85_8ms_avgteflon.yaml`
2. Define variables in `core/prediction/prediction_pipeline.py`

```python
# Fill in these variables in core/prediction/prediction_pipeline.py for the next inference batch
batches = [85,]  # Multiple batches are supported
wall_datetime_input = "2026-01-05 05:30:00"  # Prediction will not proc
model_path = "omegga_gmbh/SexingModel/model-wjnyitl3:v0"
model_name = "patchy"
```
3. Run the command to submit the prediction task
```bash
$ python submit.py submitter/task=prediction_pipeline

```

4. Automating the prediction:  Switch on the scheduled tasks on AWS ECS with command overrides `-m core.prediction.prediction_pipeline` to run the prediction pipeline in a regular interval.
