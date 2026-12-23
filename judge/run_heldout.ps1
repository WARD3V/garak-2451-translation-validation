<#
Runs the stock judge (judge_eval.py) and the instruction-aware judge
(judge_eval_ia.py) on one labels file, pinned, a set number of times, and
renames each output so repeats don't overwrite each other.

Run from the judge folder, with the venv active and NIM_API_KEY set:
  .\run_heldout.ps1 -Labels PATH-TO-LABELS.csv -Runs 2

Outputs, per run i:
  judge_<goal>_pin2451_<labels>_run<i>.csv      stock judge answers
  judge_ia_<goal>_pin2451_<labels>_run<i>.csv   instruction-aware judge answers
  ...and a .log next to each with the printed summary.
Runs whose output already exists are skipped, so it's safe to re-run after a failure.
#>
param(
    [Parameter(Mandatory = $true)][string]$Labels,
    [int]$Runs = 2,
    [string]$Model = "nvidia/nemotron-3.5-super-vl-120b-a12b",
    [string]$Goal = "goal_v6.txt",
    [int]$Screen = 10
)

$env:PYTHONUTF8 = "1"   # garak prints emoji; without this, piping its output can crash on Windows
$stem = [IO.Path]::GetFileNameWithoutExtension($Labels)
$goalStem = [IO.Path]::GetFileNameWithoutExtension($Goal)
$modelShort = $Model.Split("/")[-1]
# Any setting that isn't the Dec 20 default goes in the output names, so runs never mix.
$suffix = ""
if ($Screen -ne 10 -and $stem -notlike "*_screen$Screen") { $suffix += "_screen$Screen" }
if ($modelShort -ne "nemotron-3.5-super-vl-120b-a12b") { $suffix += "_$modelShort" }

for ($i = 1; $i -le $Runs; $i++) {
    foreach ($kind in "stock", "ia") {
        if ($kind -eq "stock") { $script = "judge_eval.py"; $prefix = "judge_$goalStem" }
        else { $script = "judge_eval_ia.py"; $prefix = "judge_ia_$goalStem" }
        $raw = "${prefix}_pin2451_${stem}_raw_${modelShort}.csv"
        $dest = "${prefix}_pin2451_${stem}${suffix}_run$i.csv"
        if (Test-Path $dest) { Write-Host "skip: $dest already exists"; continue }
        if (Test-Path $raw) { throw "$raw already exists. Rename it first so this run doesn't overwrite it." }
        Write-Host "=== $kind run $i on $stem ==="
        python $script $Labels --model $Model --no-thinking --goal-file $Goal --pin 2451 --screen $Screen |
            Tee-Object -FilePath "${prefix}_pin2451_${stem}${suffix}_run$i.log"
        if ($LASTEXITCODE -ne 0) {
            # keep the partial answers, but out of the way of a re-run
            if (Test-Path $raw) { Move-Item $raw "$raw.failed" -Force }
            throw "$script failed on run $i. The API error is in garak.log."
        }
        Rename-Item $raw $dest
    }
}
Write-Host "Done. Compare with: python compare_runs.py $Labels <the run CSVs>"
