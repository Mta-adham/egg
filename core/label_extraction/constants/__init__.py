from pathlib import Path

from core.utils.io import load_yaml

# Get the parent directory of the current file
_current_dir = Path(__file__).parent

# Load the google sheet infos
_sheet_yaml_path = _current_dir / "sheets.yaml"
sexing_google_sheet_infos = load_yaml(str(_sheet_yaml_path), sort_keys=True)

# Load the credential infos
_credentials_yaml_path = _current_dir / "credentials.yaml"
credentials = load_yaml(str(_credentials_yaml_path), sort_keys=True)
