
import os                                      # Manage folders and file paths
import matplotlib.pyplot as plt                # Create the AI timeline

events = [(1943,"McCulloch-Pitts"),(1950,"Turing test"),(1956,"Dartmouth"),(1958,"Perceptron"),(1969,"Minsky critique"),(1980,"Expert systems"),(1986,"Backpropagation"),(1997,"Deep Blue"),(1998,"LeNet"),(2012,"AlexNet"),(2016,"AlphaGo"),(2017,"Transformer"),(2022,"ChatGPT"),(2023,"GPT-4"),(2024,"AI Nobel"),(2025,"AI agents"),(2026,"Frontier models")] # Store AI events

winters = [(1974,1980,"1st AI winter"),(1987,1993,"2nd AI winter")] # Define AI winter periods
levels = [1.,-1.,2.,-2.,3.,-3.]                # Alternate event label positions

fig, ax = plt.subplots(figsize=(16,6))         # Create the timeline figure
ax.axhline(0,color="k",lw=2)                    # Draw the horizontal timeline

for a,b,name in winters:                       # Loop through AI winter periods
    ax.axvspan(a,b,color="tab:blue",alpha=0.15) # Highlight AI winter periods
    ax.text((a+b)/2,-4.3,name,ha="center",fontsize=10,color="tab:blue",fontweight="bold") # Add period labels

ax.axvspan(2022,2032,color="tab:orange",alpha=0.12) # Highlight Generative AI era
ax.text(2027,-4.3,"Generative AI era",ha="center",fontsize=10,color="tab:orange",fontweight="bold") # Label the era

for i,(year,label) in enumerate(events):       # Loop through all historical events
    y = levels[i % len(levels)]                # Alternate vertical positions
    ax.vlines(year,0,y,color="tab:red",lw=1)   # Draw a vertical event line
    ax.plot(year,0,"o",color="tab:red",zorder=3) # Mark the event on the timeline
    va = "bottom" if y>0 else "top"            # Choose text alignment
    ax.text(year,y+(0.08 if y>0 else -0.08),f"$\\bf{{{year}}}$\n{label}",ha="center",va=va,fontsize=9,zorder=4,bbox=dict(boxstyle="round,pad=0.2",fc="white",ec="none")) # Display year and event

ax.set_xlim(1938,2032)                         # Set horizontal axis limits
ax.set_ylim(-4.7,4.3)                          # Set vertical axis limits
ax.set_yticks([])                              # Hide vertical axis ticks
for s in ("left","right","top"): ax.spines[s].set_visible(False) # Hide unnecessary borders
ax.set_xlabel("Year")                          # Label horizontal axis
ax.set_title("AI Timeline",loc="left",fontsize=13,fontweight="bold") # Add graph title
fig.tight_layout()                             # Adjust graph layout

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),"figures") # Define output folder
os.makedirs(out,exist_ok=True)                 # Create folder if it does not exist
fig.savefig(os.path.join(out,"ch01_ai_timeline.png"),dpi=200,bbox_inches="tight") # Save timeline image
plt.show()                                     # Display the timeline
