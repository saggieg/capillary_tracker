import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os # Imported to help with path handling

def plot_capillary_data(csv_file):
    # 1. READ DATA
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print("Error: csv file not found.")
        return

    # Extract arrays for easier math
    time = df.iloc[:, 0].values  # Time column
    height = df.iloc[:, 1].values # Height column

    # 2. CURVE FITTING (The "Smoothness" Fix)
    if len(time) < 10:
        print("Not enough data to fit a curve.")
        return

    # 'poly_coeffs' holds the constants (a, b, c...) for the equation
    poly_coeffs = np.polyfit(time, height, deg=5)
    
    # Create the function from those coefficients
    height_function = np.poly1d(poly_coeffs)
    
    # Calculate the "Perfectly Smooth" height based on the formula
    smooth_height = height_function(time)

    # 3. CALCULATE VELOCITY FROM THE CURVE
    velocity_function = np.polyder(height_function)
    smooth_velocity = velocity_function(time)

    # 4. PLOT
    plt.figure(figsize=(12, 8))

    # -- Subplot 1: Height --
    plt.subplot(2, 1, 1)
    # Your custom pink parameters are here:
    plt.scatter(time, height, color='pink', s=5, alpha=0.8, label='Raw Data') 
    plt.plot(time, smooth_height, color='blue', linewidth=2, alpha=0.8, label='Fitted Curve (Polynomial)')
    plt.title("Capillary Rise (Curve Fitted)")
    plt.ylabel("Height (mm)")
    plt.legend()
    plt.grid(True, alpha=0.5)

    # -- Subplot 2: Velocity --
    plt.subplot(2, 1, 2)
    plt.plot(time, smooth_velocity, label='Velocity (Derived from Curve)', color='red', linewidth=2)
    
    plt.axhline(0, color='black', linewidth=1)
    plt.title("Flow Velocity (Smoothed)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Velocity (mm/s)")
    plt.legend()
    plt.grid(True, alpha=0.5)

    plt.tight_layout()

    # --- 5. SAVE THE GRAPH ---
    output_filename = 'capillary_analysis_plot.png'
    # dpi=300 makes it high resolution (good for reports)
    plt.savefig(output_filename, dpi=300)
    print(f"Graph successfully saved as '{output_filename}' in your folder.")

    plt.show()

if __name__ == "__main__":
    plot_capillary_data('capillary_data.csv')