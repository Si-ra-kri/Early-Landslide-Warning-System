<# Run a cached, no-download demonstration from PowerShell. #>
$ErrorActionPreference = 'Stop'
python run_pipeline_zones.py --skip-download
streamlit run app_demo.py
