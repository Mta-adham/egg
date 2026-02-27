#!/bin/bash

TASK_ID="$1"

aws ecs stop-task --region eu-west-1 --cluster arn:aws:ecs:eu-west-1:739526891852:cluster/omegga_dev --task "$TASK_ID"
