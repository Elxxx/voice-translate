# build_exe.ps1 - Genera TraductorVoz.exe y crea accesos directos en el Escritorio y el menú Inicio.
# Ejecutar en la carpeta donde está transcribir.py:
#     powershell -ExecutionPolicy Bypass -File .\build_exe.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "1/4 Instalando dependencias..." -ForegroundColor Cyan
python -m pip install --upgrade pyinstaller faster-whisper nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
if ($LASTEXITCODE -ne 0) { throw "Falló pip install" }

Write-Host "2/4 Ubicando las DLL de CUDA..." -ForegroundColor Cyan
$nv = python -c "import importlib.util,os; print(os.path.dirname(list(importlib.util.find_spec('nvidia.cublas').submodule_search_locations)[0]))"
if (-not (Test-Path "$nv\cublas\bin") -or -not (Test-Path "$nv\cudnn\bin")) {
    throw "No se encontraron las DLL de CUDA en $nv"
}
Write-Host "   $nv"

Write-Host "3/4 Empaquetando con PyInstaller (tarda unos minutos)..." -ForegroundColor Cyan
python -m PyInstaller --noconfirm --clean --windowed --onedir --name "TraductorVoz" `
    --collect-all faster_whisper `
    --collect-all ctranslate2 `
    --collect-all av `
    --collect-all onnxruntime `
    --add-data "$nv\cublas\bin;nvidia\cublas\bin" `
    --add-data "$nv\cudnn\bin;nvidia\cudnn\bin" `
    transcribir.py
if ($LASTEXITCODE -ne 0) { throw "Falló PyInstaller" }

$exe = Join-Path $PSScriptRoot "dist\TraductorVoz\TraductorVoz.exe"
if (-not (Test-Path $exe)) { throw "No se generó $exe" }

Write-Host "4/4 Creando accesos directos..." -ForegroundColor Cyan
$shell = New-Object -ComObject WScript.Shell
$destinos = @(
    [Environment]::GetFolderPath("Desktop"),
    (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs")
)
foreach ($d in $destinos) {
    $lnk = $shell.CreateShortcut((Join-Path $d "Traductor Voz.lnk"))
    $lnk.TargetPath = $exe
    $lnk.WorkingDirectory = Split-Path $exe
    $lnk.IconLocation = "$exe,0"
    $lnk.Description = "Transcriptor de notas de voz (Whisper)"
    $lnk.Save()
}

Write-Host ""
Write-Host "Listo." -ForegroundColor Green
Write-Host "  Ejecutable: $exe"
Write-Host "  Accesos directos: Escritorio y menú Inicio ('Traductor Voz')"