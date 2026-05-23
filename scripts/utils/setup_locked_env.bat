@echo off
REM ─── Setup .venv_locked với versions exact của OLD env_core ──────────────────
REM Use này để reproduce OLD bit-for-bit.
REM Usage: scripts\utils\setup_locked_env.bat
REM Time: ~5-10 phút lần đầu.

setlocal

echo ==================================================
echo  Setup .venv_locked (Python 3.10.20 + OLD versions)
echo ==================================================
echo.

echo [1/3] Installing Python 3.10.20 via uv...
uv python install 3.10.20
if errorlevel 1 ( echo [FAIL] Python install & exit /b 1 )

echo.
echo [2/3] Creating venv...
uv venv .venv_locked --python 3.10.20
if errorlevel 1 ( echo [FAIL] venv create & exit /b 1 )

echo.
echo [3/3] Installing locked dependencies...
uv pip install --python .venv_locked\Scripts\python.exe -r requirements-locked.txt
if errorlevel 1 ( echo [FAIL] pip install & exit /b 1 )

echo.
echo ==================================================
echo  .venv_locked ready!
echo ==================================================
echo.
echo  Verify:
.venv_locked\Scripts\python.exe -c "import sys, torch, numpy, pandas, sklearn; print(f'Python {sys.version.split()[0]}, torch {torch.__version__}, numpy {numpy.__version__}, pandas {pandas.__version__}, sklearn {sklearn.__version__}')"

echo.
echo  Run LEAF with locked env:
echo    .venv_locked\Scripts\python.exe scripts\08_run_leaf.py
echo.
echo  Compare results:
echo    .venv_locked\Scripts\python.exe scripts\utils\diff_old_vs_new.py
