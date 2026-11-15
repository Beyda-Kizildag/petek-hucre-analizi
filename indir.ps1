$ProgressPreference = 'SilentlyContinue'
$root = $PSScriptRoot
$out  = Join-Path $root 'train_images'
New-Item -ItemType Directory -Force $out | Out-Null
$fail = Join-Path $root 'basarisiz.txt'
$list = Get-Content (Join-Path $root 'labeled_urls.csv') | Where-Object { $_ -ne '' }
$n = $list.Count; $i = 0
foreach ($line in $list) {
  $i++
  $k = $line.LastIndexOf(',https')
  $name = $line.Substring(0, $k); $url = $line.Substring($k + 1)
  $dst = Join-Path $out $name
  if ((Test-Path -LiteralPath $dst) -and ((Get-Item -LiteralPath $dst).Length -gt 100000)) { continue }
  Write-Host "[$i/$n] $name"
  $ok = $false
  for ($t = 1; $t -le 3 -and -not $ok; $t++) {
    try { Invoke-WebRequest -Uri $url -OutFile $dst -UseBasicParsing -TimeoutSec 300; $ok = $true }
    catch { Write-Host "   hata, tekrar deneniyor ($t/3)"; Start-Sleep 5 }
  }
  if (-not $ok) { Add-Content -LiteralPath $fail $name }
  Start-Sleep 1
}

$zip = Join-Path $root 'test_images.zip'
if (-not (Test-Path (Join-Path $root 'test_images'))) {
  Write-Host 'Test goruntuleri indiriliyor (Google Drive)...'
  try {
    Invoke-WebRequest -Uri 'https://drive.usercontent.google.com/download?id=17wYhgSl3L_oqiccr2v08O5-q7aY5ZHYw&export=download&confirm=t' -OutFile $zip -UseBasicParsing -TimeoutSec 1800
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $root 'test_images') -Force
    Remove-Item -LiteralPath $zip
  } catch { Write-Host 'Test zip indirilemedi; Drive linkinden elle indir.'; Add-Content -LiteralPath $fail 'test_images.zip' }
}

$have = (Get-ChildItem -LiteralPath $out -File).Count
Write-Host ""
Write-Host "Bitti. Egitim goruntusu: $have / $n"
if (Test-Path -LiteralPath $fail) { Write-Host "Inmeyenler basarisiz.txt dosyasinda. Betigi tekrar calistirirsan sadece eksikleri indirir." }
Read-Host 'Kapatmak icin Enter'
