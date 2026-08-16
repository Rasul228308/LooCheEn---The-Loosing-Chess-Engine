# Build the betachess_native extension (release) and reinstall the wheel.
# Editable installs (maturin develop) do not register on this env, so the
# dev loop is: edit src -> run this script -> import betachess_native.
python -m maturin build --release --out dist
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$wheel = Get-ChildItem dist\betachess_native-*.whl | Select-Object -First 1
if (-not $wheel) { Write-Error "no wheel built"; exit 1 }
python -m pip install --force-reinstall $wheel.FullName
exit $LASTEXITCODE
