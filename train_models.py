import sys,argparse
from pathlib import Path
from datetime import datetime,timedelta,timezone
root=Path(__file__).resolve().parent
vendor=root/'.runtime'/'python-libs'
if vendor.exists() and sys.version_info[:2]==(3,14):sys.path.insert(0,str(vendor))
from ml_pipeline import train_all
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Download real NAV snapshots and train/evaluate Risk Radar models')
    parser.add_argument('--as-of',default=datetime.now(timezone(timedelta(hours=5,minutes=30))).date().isoformat())
    parser.add_argument('--offline',action='store_true',help='Rebuild models using existing local NAV CSV snapshots; no downloads')
    args=parser.parse_args()
    manifest=train_all(args.as_of,offline=args.offline)
    import runpy
    runpy.run_path(str(root/'generate_research_report.py'))
    print(f"Completed {len(manifest['funds'])} datasets; {len(manifest['errors'])} failed data-quality/training checks.")
