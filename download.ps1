# Downloads the MoneyPuck files listed on https://moneypuck.com/data.htm (non-commercial use, credit MoneyPuck.com).
# Uses the combined archives so no season is fetched twice. Re-running skips files already present;
# delete the *2026* files (and data/raw/all_teams.csv) first to refresh the current season.
$raw = Join-Path $PSScriptRoot 'data/raw'
$p = 'https://peter-tanner.com/moneypuck/downloads'
$m = 'https://moneypuck.com/moneypuck/playerData'
$files = [ordered]@{
  'dictionary_players.csv' = "$p/MoneyPuckDataDictionaryForPlayers.csv"
  'dictionary_shots.csv'   = "$p/MoneyPuck_Shot_Data_Dictionary.csv"
  'bios.csv'               = "$m/playerBios/allPlayersLookup.csv"
  'all_teams.csv'          = "$m/careers/gameByGame/all_teams.csv"
}
foreach ($k in 'skaters','goalies','lines','teams') {
  $files["season_${k}_2008_2024.zip"] = "$p/historicalOneRowPerSeason/${k}_2008_to_2024.zip"
  foreach ($y in 2025,2026) { $files["season_${k}_$y.csv"] = "$m/seasonSummary/$y/regular/$k.csv" }
}
foreach ($k in 'skaters','goalies','lines') {
  foreach ($y in '2008_to_2024','2025','2026') { $files["games_${k}_$y.zip"] = "$p/seasonPlayersSummary/$k/$y.zip" }
}
$files['shots_2007-2025.zip'] = "$p/shots_2007-2025.zip"
$files['shots_2026.zip'] = "$p/shots_2026.zip"

New-Item -ItemType Directory -Force $raw | Out-Null
$failed = 0
foreach ($name in $files.Keys) {
  $out = Join-Path $raw $name
  if (Test-Path $out) { "skip  $name"; continue }
  curl.exe -sSL --fail --retry 3 -o "$out.part" $files[$name]
  if ($LASTEXITCODE -eq 0) { Move-Item "$out.part" $out; "ok    $name  $([math]::Round((Get-Item $out).Length/1MB,1)) MB" }
  else { "FAIL  $name"; $failed++ }
  Start-Sleep -Seconds 1
}
"failed: $failed"
exit $failed
