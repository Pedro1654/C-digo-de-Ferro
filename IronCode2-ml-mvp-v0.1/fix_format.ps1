$content = Get-Content -Path "ml-engine\src\ironcode2_ml\training\train_encoder.py" -Raw -Encoding UTF8
$content = $content -replace '(self\.model\.print_trainable_parameters\(\)) (def prepare_data)', "$1`n`n    $2"
Set-Content -Path "ml-engine\src\ironcode2_ml\training\train_encoder.py" -Value $content -Encoding UTF8 -NoNewline
Write-Host "File fixed successfully!"
