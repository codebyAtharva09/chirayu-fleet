# Starts the Chirayu maintenance API for this dashboard on http://127.0.0.1:8000.
# The API's orders, acknowledgements and streamed readings are kept in .service\ next to this script,
# separate from the repository's own cmms\ store. Delete .service\ to start the live demo afresh.
$repo = Resolve-Path "$PSScriptRoot\.."  # the repository root, one level up
$store = Join-Path $PSScriptRoot ".service"
New-Item -ItemType Directory -Force $store | Out-Null
$env:CMMS_STORE = Join-Path $store "closures.json"
Set-Location $repo
# the project's virtual environment if there is one, otherwise the python on PATH
$py = if (Test-Path "$repo\.venv\Scripts\python.exe") { "$repo\.venv\Scripts\python.exe" } else { "python" }
& $py -m uvicorn api:app --host 127.0.0.1 --port 8000
