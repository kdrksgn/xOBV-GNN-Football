import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xt_calculator import generic_xt_grid

def plot_xt_heatmap(filename="xt_heatmap.png"):
    """
    Plots the Karun Singh Expected Threat (xT) grid as a heatmap.
    This provides a strong visual for the Methodology section of the SCI paper.
    """
    plt.figure(figsize=(10, 6))
    
    # We use a custom color map: from dark green (low threat) to deep red (high threat)
    cmap = sns.color_palette("YlOrRd", as_cmap=True)
    
    ax = sns.heatmap(generic_xt_grid, cmap=cmap, annot=True, fmt=".3f", 
                     cbar_kws={'label': 'Expected Threat (xT)'},
                     linewidths=.5, linecolor='gray')
                     
    plt.title('Discretized Expected Threat (xT) Spatial Grid', fontsize=16, pad=15)
    
    # Remove axis ticks to make it look like a football pitch grid
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Adding an arrow to show attacking direction
    plt.annotate('', xy=(12.2, 8.5), xytext=(0, 8.5),
            arrowprops=dict(facecolor='black', shrink=0.05, width=2, headwidth=8))
    plt.text(5.5, 8.9, 'Attacking Direction', fontsize=12, fontweight='bold', ha='center')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved as {filename}")
    plt.close()

if __name__ == "__main__":
    plot_xt_heatmap()
