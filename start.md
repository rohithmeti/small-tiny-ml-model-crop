# Quick start

## Windows (the runner)

1. Install **Python 3.10 - 3.13** from python.org. Tick **"Add python.exe to PATH"**. (3.14 is too new.)
2. Get the project into a short folder, for example `C:\small-tiny-ml-model-crop`
   (download the ZIP from GitHub and use *Extract All*, or `git clone https://github.com/rohithmeti/small-tiny-ml-model-crop.git`).
3. Double-click **`START_HERE_windows.bat`**. The first run needs internet and builds a private `.venv` (about 350 MB, a few minutes), then runs a demo.
4. Open the dashboard: in the folder, click the address bar, type `cmd`, press Enter, then run

   ```
   START_HERE_windows.bat dashboard
   ```

   Your browser opens `http://127.0.0.1:8050`. If Windows Firewall asks, allow Python on **private networks** only. Stop it with Ctrl+C.

Other steps: `START_HERE_windows.bat train`, `bench`, `test`, `all`.

If SmartScreen says "Windows protected your PC", choose **More info -> Run anyway**.
If the `.bat` is blocked, run `python setup_env.py`, then `.venv\Scripts\python run.py dashboard`.

## Linux / macOS

```
./start_linux_mac.sh dashboard
```

More detail: `README.md` (install and run) and `HOW_IT_WORKS.md` (inputs, outputs, training).
