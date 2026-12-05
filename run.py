"""Start the built app with locally bundled dependencies when available."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
try:
    import uvicorn
except ImportError:
    print('Dependencies not found. Run SETUP.bat first, then START.bat.')
    raise SystemExit(1)
if not (root/'frontend'/'dist'/'index.html').exists():
    print('Frontend build missing. Run SETUP.bat first.')
    raise SystemExit(1)
if __name__=='__main__':
    print('\nWealthWise AI is starting at http://127.0.0.1:8000\nKeep this window open. Press Ctrl+C to stop.\n')
    uvicorn.run('app:app',host='127.0.0.1',port=8000,app_dir=str(root))
