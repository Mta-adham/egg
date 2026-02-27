import boto3
from botocore.exceptions import ClientError

OMEGGA_DEV_CLUSTER = "arn:aws:ecs:eu-west-1:739526891852:cluster/omegga_dev"


def list_rules_targeting_cluster(cluster_arn: str) -> list[str]:
    events = boto3.client("events")  # EventBridge
    paginator = events.get_paginator("list_rule_names_by_target")
    rule_names: list[str] = []
    for page in paginator.paginate(TargetArn=cluster_arn):
        rule_names.extend(page.get("RuleNames", []))
    return rule_names


def set_eventbridge_rule_enabled(rule_name: str, enabled: bool) -> None:
    events = boto3.client("events")  # EventBridge
    try:
        if enabled:
            events.enable_rule(Name=rule_name)
        else:
            events.disable_rule(Name=rule_name)
    except ClientError as e:
        raise RuntimeError(f"Failed to set rule state for {rule_name}: {e}") from e


rules = list_rules_targeting_cluster(OMEGGA_DEV_CLUSTER)
print(f"Rules targeting cluster {OMEGGA_DEV_CLUSTER}:")
for r in rules:
    print(f"  {r}")


for i in [1, 2, 4]:
    schedule_name = f"scheduled-prediction-{i}"
    set_eventbridge_rule_enabled(schedule_name, enabled=False)
