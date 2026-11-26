@echo off
REM Run ONCE to add the AI colouriser (DDColor). Needs a few GB of disk space.
cd /d "%~dp0"
if not exist venv (
  py -3 -m venv venv
)
call venv\Scripts\activate
pip install torch torchvision
pip install modelscope addict simplejson sortedcontainers timm "datasets==2.21.0" setuptools
echo.
echo Done. The first time you use Colourise, the model (several hundred MB) downloads automatically.
pause
