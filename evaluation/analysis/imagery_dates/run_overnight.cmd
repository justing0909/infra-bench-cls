@echo off
rem Date recovery, then the missing-band re-download, in one detached run.
rem Both resume where they stopped, so re-running this is safe.
rem Logs: evaluation\analysis\imagery_dates\overnight.log
cd /d "%~dp0..\..\.."
set LOG=evaluation\analysis\imagery_dates\overnight.log
echo [%date% %time%] start date recovery >> %LOG%
python -X utf8 evaluation\analysis\imagery_dates\recover_scene_dates.py --workers 3 >> %LOG% 2>&1
echo [%date% %time%] start extra-band fetch >> %LOG%
python -X utf8 -m curation.fetch_extra_bands --workers 3 >> %LOG% 2>&1
echo [%date% %time%] all done >> %LOG%
