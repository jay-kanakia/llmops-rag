import json
import mlflow
import dagshub
from pathlib import Path
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

ROOT_DIR  = Path(__file__).parent.parent
HISTORICAL_RUN_PATH = ROOT_DIR/"historical_run.json"

# champion / challenger promotion tag scheme.
# One tag key `stage`; a run is either the reigning best (champion), the
# candidate under evaluation (challenger), or a dethroned former champion
# (archived). Invariants: exactly one champion, at most one challenger.
STAGE_TAG = "stage"
CHAMPION = "champion"
CHALLENGER = "challenger"
ARCHIVED = "archived"

def log_run_info(run_id : str,run_name:str):

    if HISTORICAL_RUN_PATH.exists():
        with open(HISTORICAL_RUN_PATH,"r") as file:
            historical_run = json.load(file)

    else:
        historical_run = []

    run_dict = {
        "run_id" : run_id,
        "run_name" : run_name
    }

    historical_run.append(run_dict)
    with open(HISTORICAL_RUN_PATH,"w") as file:
        json.dump(historical_run,file,indent=4)

def get_metrics_from_run(experiment_id:str,tag_name:str):
    searched_runs = mlflow.search_runs(experiment_ids=[experiment_id],
                       filter_string=f"tags.phase = '{tag_name}'",
                       output_format="list")

    all_metrics = []

    for run in searched_runs:
        metric_dict = run.data.metrics
        all_metrics.append(metric_dict)

    return all_metrics

def get_metrics_from_stage(experiment_id:str,tag_name:str):
    searched_runs = mlflow.search_runs(experiment_ids=[experiment_id],
                                       filter_string=f"tags.stage = '{tag_name}'",
                                       output_format="list")
    metric = searched_runs[0].data.metrics
    return metric

def get_metric_info(run_id:str):
    run_info = mlflow.get_run(run_id=run_id)
    metric_info = run_info.data.metrics

    return metric_info

def find_runs_by_stage(experiment_id:list[str],stage_name:str)->list:
    """Every run in the experiment currently carrying `stage=<stage_name>`."""
    return mlflow.search_runs(experiment_ids=[experiment_id],
                   filter_string=f"tags.{STAGE_TAG} = '{stage_name}'",
                   output_format='list')

def get_run_by_stage(experiment_id:str,stage_name:str):
    """The single run tagged `stage=<stage_name>`; raises unless exactly one exists."""
    runs = find_runs_by_stage(experiment_id,stage_name)
    if len(runs)!= 1:
        raise RuntimeError(
            f"Expected exactly 1 run tagged {STAGE_TAG}={stage_name!r}, found {len(runs)}. "
            f"Fix the tags in the MLflow UI (bootstrap the champion, or clear stray challengers)."
        )
    return runs[0]

def set_stage(run_id:str,stage_name:str)->None:
    """Overwrite the `stage` tag on an arbitrary run."""
    MlflowClient().set_tag(run_id=run_id,key=STAGE_TAG,value=stage_name)

def clear_stage(run_id:str)->None:
    """Remove the `stage` tag from a run; a missing tag is not an error."""
    try:
        MlflowClient().delete_tag(run_id=run_id,key=STAGE_TAG)
    except MlflowException:
        pass

def demote_stale_challengers(experiment_id:str)->int:
    """Pre-flight: clear the `stage` tag off any leftover challenger run. Returns count cleared."""
    stale = find_runs_by_stage(experiment_id=experiment_id,stage_name=CHALLENGER)
    for run in stale:
        clear_stage(run_id=run.info.run_id)
    return len(stale)

def promote_challenger(experiment_id:str)->tuple[str,str]:
    """Swap: reigning champion -> archived, challenger -> champion. Returns (old_id, new_id)."""
    challenger = get_run_by_stage(experiment_id,CHALLENGER)
    champion = get_run_by_stage(experiment_id,CHAMPION)

    set_stage(run_id=challenger.info.run_id,stage_name=CHAMPION)
    set_stage(run_id=champion.info.run_id,stage_name=ARCHIVED)

    remaining = find_runs_by_stage(experiment_id,stage_name=CHAMPION)
    if len(remaining) != 1:
        raise RuntimeError(
            f"Post-promotion invariant broken: {len(remaining)} runs tagged {STAGE_TAG}={CHAMPION!r}. "
            f"Inspect the MLflow UI immediately."
        )
    return champion.info.run_id, challenger.info.run_id


def reject_challenger(experiment_id:str)->str:
    """Clear the `stage` tag off the current challenger; champion untouched. Returns the run id."""
    challenger = get_run_by_stage(experiment_id,CHALLENGER)
    clear_stage(challenger.info.run_id)
    return challenger.info.run_id

if __name__ == "__main__":

    # dagshub init
    dagshub.init(repo_owner='jay-kanakia', repo_name='llmops-rag', mlflow=True)

    # set tracking uri
    mlflow.set_tracking_uri("https://dagshub.com/jay-kanakia/llmops-rag.mlflow/")

    # set the experiment name
    mlflow.set_experiment(experiment_name="rag_app")

    experiment_id = mlflow.get_experiment_by_name(name="rag_app").experiment_id

    # searched_runs = get_metrics_from_run(experiment_id=experiment_id,tag_name="noise_threshold")
    # print(searched_runs)




