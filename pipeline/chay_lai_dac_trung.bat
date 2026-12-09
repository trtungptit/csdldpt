@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Buoc 1/3: trich lai 70 dac trung cho 1328 file bang code NumPy...
python extract_features.py
if errorlevel 1 goto loi
cd ..\csdl
echo Buoc 2/3: nap lai CSDL PostgreSQL...
python tao_csdl.py
if errorlevel 1 goto loi
echo Buoc 3/3: kiem tra CSDL va danh gia...
python kiem_tra_csdl.py
echo XONG. Gui lai cho Claude: thu muc pipeline\ket_qua\bang va file csdl\ket_qua_csdl.md
pause
exit /b
:loi
echo Co loi, chup man hinh gui Claude.
pause
