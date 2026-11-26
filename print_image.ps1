# Prints one picture through the standard Windows print dialog (choose a printer, Preferences, copies...).
# Used by Bikebase's right-click > Print.  Usage: powershell -STA -File print_image.ps1 "C:\path\picture.png" "Title"
param([string]$ImagePath, [string]$Title = "Bikebase photo", [switch]$Mono, [string]$Orientation = "auto")
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$script:img = [System.Drawing.Image]::FromFile($ImagePath)
$doc = New-Object System.Drawing.Printing.PrintDocument
$doc.DocumentName = $Title
# quarter-inch margins (units are 1/100 inch); in Auto mode landscape pictures start on a landscape page
$doc.DefaultPageSettings.Margins = New-Object System.Drawing.Printing.Margins(25, 25, 25, 25)
if ($Orientation -eq "landscape") { $doc.DefaultPageSettings.Landscape = $true }
elseif ($Orientation -eq "portrait") { $doc.DefaultPageSettings.Landscape = $false }
else { $doc.DefaultPageSettings.Landscape = ($script:img.Width -gt $script:img.Height) }
# "Black and white" starts the printer in its greyscale mode (the picture itself is already greyscale)
if ($Mono) { $doc.DefaultPageSettings.Color = $false } else { $doc.DefaultPageSettings.Color = $true }

$doc.add_PrintPage({
    param($sender, $e)
    $area = $e.MarginBounds
    $scale = [Math]::Min($area.Width / $script:img.Width, $area.Height / $script:img.Height)
    $w = [single]($script:img.Width * $scale)
    $h = [single]($script:img.Height * $scale)
    $x = [single]($area.Left + ($area.Width - $w) / 2)
    $y = [single]($area.Top + ($area.Height - $h) / 2)
    $e.Graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $e.Graphics.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
    $e.Graphics.DrawImage($script:img, $x, $y, $w, $h)
    $e.HasMorePages = $false
})

# a hidden, always-on-top window to own the dialog, so it opens in front of the browser
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.ShowInTaskbar = $false
$owner.Opacity = 0
$owner.StartPosition = "CenterScreen"
$owner.Show()
$owner.Activate()

$dlg = New-Object System.Windows.Forms.PrintDialog
$dlg.Document = $doc
$dlg.UseEXDialog = $true
$dlg.AllowSomePages = $false
$dlg.AllowSelection = $false

try {
    if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
        $doc.Print()
        Write-Output "PRINTED"
    } else {
        Write-Output "CANCELLED"
    }
} finally {
    $owner.Close()
    $script:img.Dispose()
}
