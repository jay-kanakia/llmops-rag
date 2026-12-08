import json
import dagshub
import mlflow
import pytest

from pathlib import Path
from typing import Literal
from utils.mlflow_utils import get_metrics_from_stage,get_run_by_stage,CHAMPION,CHALLENGER

ROOT_DIR = Path(__file__).parent.parent
HISTORICAL_RUN_PATH = ROOT_DIR/"historical_run.json"
THRESHOLD_PATH = ROOT_DIR/"threshold.json"

MULTIPLER = 2


def load_threshold(threshold_path : Path | str, threshold_type : Literal['noise_threshold','historical_threshold'])->dict:

    if isinstance(threshold_path,str):
        threshold_path = Path(threshold_path)

    if threshold_path.exists():
        with open (threshold_path,"r") as file:
            threshold = json.load(file)

        return threshold[threshold_type]
        
    else:
        raise ValueError("File does not exist")

# dagshub init
dagshub.init(repo_owner='jay-kanakia', repo_name='llmops-rag', mlflow=True)

# set tracking uri
mlflow.set_tracking_uri("https://dagshub.com/jay-kanakia/llmops-rag.mlflow/")

# get experiment id
experiment_id = mlflow.get_experiment_by_name(name="rag_app").experiment_id
latest_metrics = get_run_by_stage(experiment_id=experiment_id,stage_name=CHALLENGER).data.metrics

noise_threshold = load_threshold(threshold_path=THRESHOLD_PATH,threshold_type="noise_threshold")
historical_threshold = load_threshold(threshold_path=THRESHOLD_PATH,threshold_type="historical_threshold")

champion_metrics = get_metrics_from_stage(experiment_id=experiment_id,tag_name=CHAMPION)

champion_metrics_names = list(champion_metrics.keys())
latest_metrics_names = list(latest_metrics.keys())

def test_similar_metric_names():
    assert champion_metrics_names == latest_metrics_names, "comparison metrics different, use same metrics for comparison only"
    if not champion_metrics_names == latest_metrics_names:
        pytest.exit(reason="Comparison metrics are different")

@pytest.mark.parametrize(argnames='metric',argvalues=latest_metrics_names)
def test_regression_on_metrics(metric:str):

    historical_th = MULTIPLER*historical_threshold[metric]
    noise_th = MULTIPLER*noise_threshold[metric]
    stage_value = champion_metrics[metric]
    latest_value = latest_metrics[metric]

    lower_bound = stage_value - (historical_th + noise_th)

    assert latest_value>lower_bound, f"Metric {metric} regressed"