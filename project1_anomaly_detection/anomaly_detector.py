import pandas as pd
import numpy as np

class IndexAnomalyDetector:
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None

    def load_data(self):
        print("Loading from:", self.filepath)
        self.df = pd.read_csv(self.filepath)
        print("Data loaded:")
        print(self.df)


    def detect_missing_values(self):
        missing = self.df[self.df['value'].isna()]
        return missing

    def detect_zero_values(self):
        zeros = self.df[self.df['value'] == 0]
        return zeros

    def detect_spikes(self, threshold=0.05):
        self.df['pct_change'] = self.df['value'].pct_change()
        spikes = self.df[self.df['pct_change'].abs() > threshold]
        return spikes

    def detect_stale_values(self):
        stale = self.df[self.df['value'].diff() == 0]
        return stale

    def run_all_checks(self):
        print("\n=== Running Data Quality Checks ===")

        print("\n[1] Missing Values:")
        print(self.detect_missing_values())

        print("\n[2] Zero Values:")
        print(self.detect_zero_values())

        print("\n[3] Sudden Spikes:")
        print(self.detect_spikes())

        print("\n[4] Stale Values:")
        print(self.detect_stale_values())


if __name__ == "__main__":
    detector = IndexAnomalyDetector("data/index_sample_data.csv")
    detector.load_data()
    detector.run_all_checks()
