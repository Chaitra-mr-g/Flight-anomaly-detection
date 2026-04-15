
def create_features(df):
    # Example engineered features
    df['speed_altitude_ratio'] = df['speed'] / (df['altitude'] + 1)
    df['temp_pressure_interaction'] = df['temperature'] * df['pressure']
    return df