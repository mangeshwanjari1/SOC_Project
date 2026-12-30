"""Re-run all experiments on a locally authorized copy of the dataset."""
import argparse, os, sys, subprocess, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    a=parser.parse_args()
    data=a.data.resolve()
    missing=[str(data/f"{n}_{v}.csv") for n in ["Delhi","Club","Elections","Sports","Verdict"] for v in ["train","test","edges"] if not (data/f"{n}_{v}.csv").is_file()]
    if missing: parser.error("Missing input files: "+", ".join(missing))
    env=os.environ.copy()
    for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]: env[key]="1"
    for file in ["empirical_analysis.py","additional_checks.py","revision_statistics.py","revision_forecasts.py","make_revision_figures.py"]:
        cmd=[sys.executable,str(ROOT/"code"/file)]
        if file!="make_revision_figures.py":cmd.append(str(data))
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    dest=ROOT/"results"/"legacy";dest.mkdir(parents=True,exist_ok=True)
    for file in ["dataset_summary.csv","avalanche_sensitivity.csv","stance_forecast.csv","direction_sensitivity.csv","test_avalanches.csv","empirical_avalanche_ccdf.png"]:
        shutil.copy2(ROOT/"code"/file,dest/file)
    subprocess.run([sys.executable,str(ROOT/"check_results.py")],check=True)
if __name__=="__main__":main()
