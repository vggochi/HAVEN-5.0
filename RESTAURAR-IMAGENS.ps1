$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$paths = @('frontend/Logo.png','frontend/assets/icons/inicio.png','frontend/assets/icons/tradutor.png','frontend/assets/icons/texto.png','frontend/assets/icons/aprendizado.png','frontend/assets/icons/historico.png','frontend/assets/icons/perfil.png')
foreach ($path in $paths) {
  $target = Join-Path $root $path
  $temp = "$target.download"
  try {
    Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/vggochi/Haven/main/$path" -OutFile $temp
    $bytes = [IO.File]::ReadAllBytes($temp)
    if ($bytes.Length -lt 8 -or [BitConverter]::ToString($bytes[0..7]) -ne '89-50-4E-47-0D-0A-1A-0A') { throw 'Arquivo recebido nao e PNG.' }
    Move-Item -Force $temp $target
    Write-Host "Restaurado: $path"
  } catch { Remove-Item $temp -ErrorAction SilentlyContinue; Write-Warning "Mantida a imagem local: $path. $($_.Exception.Message)" }
}
