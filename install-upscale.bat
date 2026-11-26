@echo off
REM Only needed if start.bat could not install the AI upscaler (Real-ESRGAN) by itself.
cd /d "%~dp0"
if not exist venv (
  py -3 -m venv venv
)
call venv\Scripts\activate
pip install torch torchvision
pip install spandrel
echo.
echo Done. The first time you use Upscale image, the model (about 65 MB) downloads automatically.
pause
