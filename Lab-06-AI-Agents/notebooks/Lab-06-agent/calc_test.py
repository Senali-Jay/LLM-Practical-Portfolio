import subprocess, time
import pygetwindow as gw

subprocess.Popen("calc.exe")
time.sleep(3)
print([w.title for w in gw.getAllWindows() if w.title])