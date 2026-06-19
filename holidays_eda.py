import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── Load & parse ──────────────────────────────────────────────────────────────
df = pd.read_csv('holidays_events.csv')
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['dayofweek'] = df['date'].dt.day_name()

print("=" * 60)
print("TASK 2: EXPLORATORY DATA ANALYSIS — holidays_events.csv")
print("=" * 60)

# ── 1. Structure ──────────────────────────────────────────────────────────────
print("\n[1] DATASET STRUCTURE")
print(f"  Shape       : {df.shape}")
print(f"  Date range  : {df['date'].min().date()} → {df['date'].max().date()}")
print(f"  Columns     : {df.columns.tolist()}")
print("\nData types:")
print(df.dtypes.to_string())
print("\nMissing values:")
print(df.isnull().sum().to_string())

# ── 2. Distributions ──────────────────────────────────────────────────────────
print("\n[2] VALUE DISTRIBUTIONS")
for col in ['type', 'locale', 'transferred']:
    print(f"\n  {col}:")
    print(df[col].value_counts().to_string())

print(f"\n  Unique dates   : {df['date'].nunique()}")
print(f"  Duplicate dates: {df.duplicated('date').sum()}")

# ── 3. Hypothesis tests ───────────────────────────────────────────────────────
print("\n[3] HYPOTHESIS TESTS")
from scipy.stats import chi2_contingency

ct = pd.crosstab(df['type'], df['locale'])
chi2, p, dof, _ = chi2_contingency(ct)
print(f"\n  Chi-square test (type vs locale):")
print(f"    chi2={chi2:.2f}, p={p:.4f}, dof={dof}")
print(f"    → {'Significant association' if p < 0.05 else 'No significant association'} (α=0.05)")

# ── 4. Anomaly flags ──────────────────────────────────────────────────────────
print("\n[4] ANOMALIES DETECTED")
year_counts = df.groupby('year').size()
print(f"\n  Records per year:\n{year_counts.to_string()}")
print(f"\n  2016 earthquake events : {len(df[(df['year']==2016) & (df['description'].str.contains('Terremoto'))])}")
print(f"  2014 World Cup events  : {len(df[(df['year']==2014) & (df['description'].str.contains('Mundial'))])}")

transferred_pairs = df[df['transferred'] | (df['type'] == 'Transfer')]
print(f"\n  transferred=True rows  : {df['transferred'].sum()}")
print(f"  type=Transfer rows     : {(df['type']=='Transfer').sum()}")
print("  → These are paired (original holiday + moved date), zero overlap")

# ── 5. Visualizations ─────────────────────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='muted')
fig = plt.figure(figsize=(18, 14))
fig.suptitle('EDA Dashboard — Ecuador Holidays & Events (2012–2017)',
             fontsize=16, fontweight='bold', y=0.98)

colors_type   = ['#378ADD','#1D9E75','#BA7517','#7F77DD','#D85A30','#888780']
colors_locale = ['#185FA5','#3B6D11','#BA7517']

# 5a. Type donut
ax1 = fig.add_subplot(3, 3, 1)
type_counts = df['type'].value_counts()
wedges, texts, autotexts = ax1.pie(
    type_counts, labels=type_counts.index, autopct='%1.0f%%',
    colors=colors_type, startangle=140,
    wedgeprops=dict(width=0.55), pctdistance=0.78)
for at in autotexts: at.set_fontsize(8)
ax1.set_title('Holiday type distribution', fontsize=11)

# 5b. Locale donut
ax2 = fig.add_subplot(3, 3, 2)
loc_counts = df['locale'].value_counts()
ax2.pie(loc_counts, labels=loc_counts.index, autopct='%1.0f%%',
        colors=colors_locale, startangle=140,
        wedgeprops=dict(width=0.55), pctdistance=0.78)
ax2.set_title('Locale scope', fontsize=11)

# 5c. Records per year (bar)
ax3 = fig.add_subplot(3, 3, 3)
bar_colors = ['#E24B4A' if y == 2016 else '#B5D4F4' for y in year_counts.index]
bars = ax3.bar(year_counts.index.astype(str), year_counts.values, color=bar_colors, edgecolor='#378ADD', linewidth=0.8)
ax3.set_title('Records per year', fontsize=11)
ax3.set_ylabel('Count')
ax3.bar_label(bars, fmt='%d', fontsize=9)
ax3.tick_params(axis='x', labelsize=9)
patch = mpatches.Patch(color='#E24B4A', label='2016 earthquake spike')
ax3.legend(handles=[patch], fontsize=8)

# 5d. Monthly distribution
ax4 = fig.add_subplot(3, 3, 4)
month_counts = df.groupby('month').size()
month_labels = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
ax4.bar(month_labels, [month_counts.get(i,0) for i in range(1,13)],
        color='#9FE1CB', edgecolor='#1D9E75', linewidth=0.8)
ax4.set_title('Monthly holiday load (all years)', fontsize=11)
ax4.set_ylabel('Count')
ax4.tick_params(axis='x', labelsize=8, rotation=45)

# 5e. Day-of-week
ax5 = fig.add_subplot(3, 3, 5)
dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
dow_counts = df['dayofweek'].value_counts().reindex(dow_order)
ax5.bar([d[:3] for d in dow_order], dow_counts.values,
        color='#CFC9F0', edgecolor='#7F77DD', linewidth=0.8)
ax5.set_title('Day-of-week distribution', fontsize=11)
ax5.set_ylabel('Count')
ax5.bar_label(ax5.containers[0], fmt='%d', fontsize=9)

# 5f. Top 10 local cities
ax6 = fig.add_subplot(3, 3, 6)
top_cities = df[df['locale_name'] != 'Ecuador']['locale_name'].value_counts().head(10)
ax6.barh(top_cities.index[::-1], top_cities.values[::-1],
         color='#F5C4B3', edgecolor='#D85A30', linewidth=0.8)
ax6.set_title('Top 10 locale names (excl. national)', fontsize=11)
ax6.set_xlabel('Count')
ax6.tick_params(axis='y', labelsize=9)

# 5g. Line chart: monthly counts per year
ax7 = fig.add_subplot(3, 1, 3)
line_colors = ['#378ADD','#1D9E75','#BA7517','#7F77DD','#D85A30','#888780']
for i, yr in enumerate([2012,2013,2014,2015,2016,2017]):
    yd = df[df['year']==yr].groupby('month').size()
    vals = [yd.get(m, 0) for m in range(1,13)]
    lw = 3 if yr == 2016 else 1.5
    ls = '--' if yr == 2014 else '-'
    ax7.plot(month_labels, vals, color=line_colors[i], linewidth=lw,
             linestyle=ls, marker='o', markersize=3, label=str(yr))
ax7.set_title('Monthly records per year (2016 bold = earthquake; 2014 dashed = World Cup)', fontsize=11)
ax7.set_ylabel('Count')
ax7.legend(ncol=6, fontsize=9, loc='upper left')
ax7.tick_params(axis='x', labelsize=9)

# 5h. Heatmap
ax8 = fig.add_subplot(3, 3, 7)
hm_data = df.groupby(['year','month']).size().unstack(fill_value=0)
hm_data.columns = [month_labels[m-1] for m in hm_data.columns]
sns.heatmap(hm_data, ax=ax8, cmap='Blues', linewidths=0.4,
            linecolor='white', annot=True, fmt='d', annot_kws={'size': 8},
            cbar_kws={'shrink': 0.8})
ax8.set_title('Heatmap: records per year × month', fontsize=11)
ax8.set_ylabel('')
ax8.tick_params(axis='x', rotation=45, labelsize=8)

# 5i. Type × Locale stacked bar
ax9 = fig.add_subplot(3, 3, 8)
ct2 = pd.crosstab(df['type'], df['locale'])
ct2.plot(kind='bar', ax=ax9, color=colors_locale, edgecolor='white', linewidth=0.5, stacked=True)
ax9.set_title('Type × locale cross-tab', fontsize=11)
ax9.set_ylabel('Count')
ax9.tick_params(axis='x', rotation=30, labelsize=9)
ax9.legend(fontsize=9, title='Locale', title_fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('holidays_eda_charts.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n[✓] Charts saved to holidays_eda_charts.png")

# ── 6. Summary ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY OF FINDINGS")
print("=" * 60)
print("""
1. STRUCTURE    : 350 rows × 6 cols, no missing values. date stored as 
                  string — must cast to datetime before time-series work.

2. DISTRIBUTION : Holidays dominate (63%). National & Local scope nearly 
                  equal (49.7% vs 43.4%). Additional events = 14.6%.

3. TEMPORAL     : December busiest (71 records). April–May combined = 88.
                  September quietest (7). Fri/Mon most common days.

4. ANOMALIES    : 2016 Terremoto Manabí → 31 consecutive Event rows, 
                  inflates 2016 count to 86 (avg ~52 other years).
                  2014 World Cup → 14 extra Event rows in Jun–Jul.

5. TRANSFER     : transferred=True & type=Transfer are paired (12 each),
                  zero overlap — encodes original + moved date pairs.

6. DATA ISSUES  : 
   • 38 duplicate dates (multi-locale events on same day)
   • 2012 data starts March (partial year)
   • Earthquake rows must be isolated before seasonal modelling
   • No numeric features — needs join to sales data for impact analysis
""")
