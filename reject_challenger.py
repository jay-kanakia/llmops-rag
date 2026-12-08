"""Reject the current challenger run.

Run this when a gate test fails:

    uv run python reject_challenger.py            # clear the challenger tag
    uv run python reject_challenger.py --dry-run  # just show which run would be cleared

The challenger's `stage` tag is deleted (the run and its metrics stay in MLflow,
just unlabelled). The champion is left untouched.
"""

import dagshub
import mlflow
from utils.mlflow_utils import CHALLENGER, get_run_by_stage, reject_challenger

# Import Python's built-in library for parsing command-line flags and arguments
import argparse

# Initialize the CLI argument parser using the file's top docstring as the --help text
parser = argparse.ArgumentParser(description=__doc__)

# Register the optional '--dry-run' boolean flag (True if passed, False otherwise)
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="resolve and print the challenger, make no tag changes",
)

# Parse the arguments passed in the terminal and store them in the 'args' object
args = parser.parse_args()


dagshub.init(repo_owner='jay-kanakia', repo_name='llmops-rag', mlflow=True)
mlflow.set_tracking_uri("https://dagshub.com/jay-kanakia/llmops-rag.mlflow/")
mlflow.set_experiment(experiment_name="rag_app")
experiment_id = mlflow.get_experiment_by_name(name="rag_app").experiment_id

# Fetch the active MLflow run currently tagged as the challenger
challenger = get_run_by_stage(experiment_id,CHALLENGER)

# Display the matched challenger's unique run ID and human-readable run name
print(f"challenger : {challenger.info.run_id}  ({challenger.info.run_name})")

# Check if the user passed '--dry-run' in the terminal
if args.dry_run:
    # Preview mode: exit without modifying any tags in MLflow
    print("--dry-run: no tags changed")
else:
    # Live mode: delete the 'stage' tag from the challenger run in MLflow
    reject_challenger(experiment_id)
    # Confirm that the tag was successfully cleared from the challenger run
    print(f"cleared stage tag from {challenger.info.run_id}")
