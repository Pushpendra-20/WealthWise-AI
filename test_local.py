import sys,unittest
from pathlib import Path
root=Path(__file__).resolve().parent
vendor=root/'.runtime'/'python-libs'
if vendor.exists() and sys.version_info[:2]==(3,14):sys.path.insert(0,str(vendor))
suite=unittest.TestSuite()
for pattern in ['test_engine.py','test_resilience.py','test_resilience_api.py','test_radar.py','test_spending.py']:
    suite.addTests(unittest.defaultTestLoader.discover(str(root/'tests'),pattern=pattern))
result=unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
