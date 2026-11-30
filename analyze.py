"""Descriptive analysis of real collected data; use --data for a smoke test."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='ORD_project/ORD_model_data.csv')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(df.groupby('split').Delayed.agg(['size', 'mean']))
    df['year_month'] = pd.to_datetime(df.FlightDate).dt.to_period('M').astype(str)
    df['forecast_wet'] = df.precipitation.gt(0).where(df.precipitation.notna())
    df['forecast_wind_band'] = pd.cut(df.wind_speed_10m, [-float('inf'), 10, 20, 30, float('inf')], labels=['<=10','10–20','20–30','>30'])
    for col in ['year_month', 'scheduled_departure_hour', 'Reporting_Airline', 'Dest', 'forecast_wet', 'forecast_wind_band']:
        table = df.groupby(col, observed=True).Delayed.agg(flights='size', delay_rate='mean')
        table.to_csv(out / f'delays_by_{col}.csv')
        shown = table
        if col in ['Reporting_Airline', 'Dest']:
            shown = table.nlargest(15, 'flights')
        if shown.empty:
            continue
        ax = (shown.delay_rate * 100).plot.bar(figsize=(10, 5))
        ax.set_ylabel('Delayed arrivals (%)')
        ax.set_title(f'Delay rate by {col}')
        plt.tight_layout()
        plt.savefig(out / f'delays_by_{col}.png', dpi=150)
        plt.close()

if __name__ == '__main__':
    main()
