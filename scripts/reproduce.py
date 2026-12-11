"""Recreate presentation analyses from frozen inputs and saved model forecasts."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/weather_model_comparison_2024_2025'
STAGES={
 'tables':['report_offshore_weather_comparison.py'],
 'overview':['plot_all_models_rmae.py','plot_weather_rmae.py','plot_weather_power_improvements.py'],
 'speed':['plot_timesfm3_winners_by_speed.py','plot_timestral_winners_by_speed.py','check_icon_d2_weather_power_speed.py'],
 'direction':['plot_direction_power_comparisons.py','plot_direction_polar.py'],
 'audit':['audit_icon_d2_evaluation.py','audit_weather_power_reduction_magnitudes.py'],
}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['all',*STAGES],default='all');args=p.parse_args()
    if not (OUT/'prepared').exists() or not (OUT/'forecasts').exists():
        raise SystemExit('Data missing: run python scripts/fetch_data.py first')
    for stage,files in STAGES.items():
        if args.stage not in ['all',stage]:continue
        for name in files:
            print(f'[{stage}] {name}',flush=True)
            subprocess.run([sys.executable,str(ROOT/'scripts'/name)],cwd=ROOT,check=True)
    folders=['all_models_rmae_figures','weather_power_improvement_figures','icon_d2_evaluation_audit','wind_direction_power_figures','weather_power_reduction_audit']
    for name in folders:
        for file in (OUT/name).glob('*'):
            if file.suffix in ['.png','.pdf']:
                dest=ROOT/'results/figures'/name/file.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,dest)
            elif file.suffix in ['.csv','.json']:
                dest=ROOT/'results/tables'/name/file.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,dest)
    for file in OUT.glob('*.csv'):
        shutil.copy2(file,ROOT/'results/tables'/file.name)
    print('Reproduction complete. Exact figures extracted from the source deck remain in results/presented/.')
if __name__=='__main__':main()
