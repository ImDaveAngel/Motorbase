@echo off
REM Makes the AI upscaler use your NVIDIA graphics card (e.g. RTX 50 series) instead of the slow processor.
REM Close Bikebase first (close its black window), then double-click this file.
cd /d "%~dp0"
if not exist venv (
  py -3 -m venv venv
)
call venv\Scripts\activate
echo Removing the processor-only PyTorch...
pip uninstall -y torch torchvision
echo.
echo Installing PyTorch with NVIDIA CUDA support (a large download, several GB - please be patient)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install spandrel
echo.
echo Checking the graphics card...
python -c "import torch; ok=torch.cuda.is_available(); print('CUDA available:', ok); print('Card:', torch.cuda.get_device_name(0) if ok else 'none found'); x=torch.randn(64,64,device='cuda') @ torch.randn(64,64,device='cuda') if ok else None; print('Test calculation on the card worked.' if ok else 'The app will still work, just slowly.')"
echo.
echo If it says "CUDA available: True" you're done - start Bikebase as usual.
pause
