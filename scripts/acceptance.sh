#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
project=$(dirname -- "$root")
cd "$project"
export PYTHONPATH="$root/src:$project/Code:$root/.testdeps"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python="$project/.venv/bin/python"
wrap=("$python" "$root/scripts/verify_command.py" --cwd "$project")
case "${1:-suite}" in
  parser) "${wrap[@]}" --name parser-unit -- "$python" -m pytest -p no:cacheprovider -q CiteMem/tests/test_tool_parser_strict.py ;;
  leakage) "${wrap[@]}" --name v21-zero-leakage --fixture "$project/Final-paper/docs/PROJECT_DESIGN_HANDBOOK.md" -- "$python" -m pytest CiteMem/tests/test_zero_leakage.py -v -p no:cacheprovider ;;
  suite) "${wrap[@]}" --name offline-suite --fixture "$project/Final-paper/docs/PROJECT_DESIGN_HANDBOOK.md" --fixture "$root/configs/model_local.yaml" --fixture "$root/configs/judge_local_embedding.yaml" --fixture "$project/config_local_7b.yaml" --fixture "$project/configs/deepseek.yaml" -- "$python" -m pytest CiteMem/tests -v -p no:cacheprovider ;;
  routing) "${wrap[@]}" --name upstream-model-routing --fixture "$project/Code/trinity/common/model_config.py" -- "$python" -m unittest discover -s Code/tests/common -p model_config_test.py -v ;;
  local-static) "${wrap[@]}" --name citemem-model-static --fixture "$project/Code/scripts/check_model_yaml.py" -- "$python" "$root/scripts/check_project_routes.py" ;;
  static) "${wrap[@]}" --name upstream-model-static --fixture "$project/Code/scripts/check_model_yaml.py" -- "$python" Code/scripts/check_model_yaml.py ;;
  *) exit 2 ;;
esac
