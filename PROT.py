from matplotlib.pylab import chisquare
import numpy as np
import pandas as pd
import matplotlib.pyplot as mt
import seaborn as sns
from scipy import stats
pe = pd.read_csv("Electric_People.csv")
pe.rename(columns={'Electric Range': 'Electric Vehicle Range'}, inplace=True)
print("####################### Print the Information about the Data ######################")
pe.info()
print("####################### Print some Statisical values of the Data ####################")
de = pe.describe()
print(de)
print("######################Print the count exactly how n=many values are null############")
print(pe.isnull().sum())
print("#################### Print Duplicates values sum #########")
print(pe.duplicated().sum())
print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
print(pe['State'].unique())
print(pe['County'].unique())
print(pe.nunique())
print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
print(pe.rename(columns={'Clean Alternative Fuel Vehicle (CAFV) Eligibility': 'CAFV'}))

print("################# Outlier Detection using IQR (Interquartile Range)##########################")
Q1 = pe['Electric Vehicle Range'].quantile(0.25)
Q3 = pe['Electric Vehicle Range'].quantile(0.75)
IQR = Q3 - Q1
lb = Q1 - 1.5 * IQR
ub = Q3 + 1.5 * IQR
print(f"\nIQR for Electric Vehicle Range: {IQR}")
print(f"Outlier Bounds: {lb} to {ub}")

print("\n ########### CORRELATION AND COVARIANCE #################---")
print("Correlation:\n", pe[['Model Year', 'Electric Vehicle Range']].corr())
print("\nCovariance:\n", pe[['Model Year', 'Electric Vehicle Range']].cov())

# ==========================================
print("################# DATA VISUALIZATION #################")
print("################# Histogram for Electric Vehicle Range #################")
mt.figure(figsize=(6, 6))
sns.histplot(pe['Electric Vehicle Range'], bins=40, color='orange')

mt.title('Distribution of Electric Vehicle Range (miles) Histogram')
mt.show()
print("################# KDE Plot for Electric Vehicle Range #################")
mt.figure(figsize=(10, 6))
sns.kdeplot(pe['Electric Vehicle Range'], color='blue', fill=True)
mt.title('Distribution of Electric Vehicle Range (miles) KDE Plot')
mt.show()

print("################# Advanced Visualization Segment #################")

print("################# Correlation Heatmap for Numeric Data #################")
mt.figure(figsize=(10, 8))
numeric_cols = pe.select_dtypes(include=[np.number]).drop(columns=['Postal Code', 'DOL Vehicle ID', '2020 Census Tract'])
sns.heatmap(numeric_cols.corr(), annot=True, cmap='YlGnBu', fmt=".2f")
mt.title('Correlation Heatmap (Coefficients: -1 to 1)')
mt.show()

print("################# Pivot Heatmap: Avg Range by Make & Type #################")
top_makes = pe['Make'].value_counts().head(10).index
pivot_data = pe[pe['Make'].isin(top_makes)].pivot_table(
    values='Electric Vehicle Range', index='Make', columns='Electric Vehicle Type', aggfunc='mean'
)
mt.figure(figsize=(10, 6))
sns.heatmap(pivot_data, annot=True, cmap='RdYlGn', fmt=".1f")
mt.title('Average Electric Vehicle Range (miles) Heatmap by Make vs Type')
mt.show()

print("################# Pairplot for Relationship Trends #################")
sns.pairplot(pe[['Model Year', 'Electric Vehicle Range', 'Electric Vehicle Type']].sample(500),
             hue='Electric Vehicle Type', palette='husl')
mt.show()
print("################# Boxplot for Outliers #################")
mt.figure(figsize=(10, 6))
sns.boxplot(x=pe['Electric Vehicle Range'], palette='Set2')
mt.title('Boxplot for Outlier Detection (Electric Vehicle Range in miles)')
mt.show()

print("################# Bar Chart of Top Makes #################")
mt.figure(figsize=(12, 6))
# Calculate average range for top 10 makes
top_makes_avg_range = pe[pe['Make'].isin(pe['Make'].value_counts().head(10).index)].groupby('Make')['Electric Vehicle Range'].mean().sort_values(ascending=False)

print("Define a list of distinct colors for the top manufacturers (e.g., using 'tab10' colormap)")
base_makes_colors = [mt.cm.tab10(i) for i in range(len(top_makes_avg_range))]
makes_colors = []
for i, make_name in enumerate(top_makes_avg_range.index):
    if make_name == 'BMW':
        makes_colors.append('#0070c7') # A common BMW blue hex code
    else:
        makes_colors.append(base_makes_colors[i])

ax = top_makes_avg_range.plot(kind='bar', color=makes_colors)
mt.title('Top 10 EV Manufacturers by Average Electric Vehicle Range (miles)')
mt.xticks(rotation=45)
mt.ylabel('Average Electric Vehicle Range (miles)')
mt.tight_layout()
# Removed colorbar as discrete colors are used
mt.show()

print("################# Scatter Plot: Model Year vs Electric Vehicle Range #################")
mt.figure(figsize=(10, 6))
sns.scatterplot(data=pe, x='Model Year', y='Electric Vehicle Range', hue='Electric Vehicle Type', palette='Set1')
mt.title('Model Year vs Electric Vehicle Range (miles)')
mt.show()
print("################# Pie Chart: Electric Vehicle Type #################")
mt.figure(figsize=(8, 8))
type_counts = pe['Electric Vehicle Type'].value_counts()
mt.pie(type_counts, labels=type_counts.index, autopct='%1.1f%%',
        startangle=140, colors=["#f59105e7","#3a0fe2"], explode=(0.05, 0))
mt.title('Distribution of EV Types (Percentage)')
mt.show()

print("################# Pie Chart: Top 5 Manufacturers Market Share #################")
mt.figure(figsize=(8, 8))
top_5 = pe['Make'].value_counts().head(5)
others = pd.Series({'Others': pe['Make'].value_counts().iloc[5:].sum()})
market_share = pd.concat([top_5, others])

mt.pie(market_share, labels=market_share.index, autopct='%1.1f%%',
        startangle=140, colors=mt.cm.Set3.colors, explode=(0.1, 0.1, 0.1, 0.1, 0.1, 0))
mt.title('Market Share (Top 5 Makes vs Others) (Percentage)')
mt.show()

print("################# Pie Chart: CAFV Eligibility Status #################")
mt.figure(figsize=(10, 8))
cafv_data = pe['Clean Alternative Fuel Vehicle (CAFV) Eligibility'].value_counts()
mt.pie(cafv_data, labels=None, autopct='%1.1f%%', startangle=140)
mt.legend(cafv_data.index, loc="best")
mt.title('CAFV Eligibility Distribution (Percentage)')
mt.show()

print("################# STATISTICAL ANALYSIS #################")

print("################# Hypothesis Testing: T-Test (Comparing BEV vs PHEV Range) #################")
bev_range = pe[pe['Electric Vehicle Type'] == 'Battery Electric Vehicle (BEV)']['Electric Vehicle Range']
phev_range = pe[pe['Electric Vehicle Type'] == 'Plug-in Hybrid Electric Vehicle (PHEV)']['Electric Vehicle Range']
t_stat, t_p = stats.ttest_ind(bev_range, phev_range)
print(f"Independent T-test: t = {t_stat}, p = {t_p}")
print("################# Trend Analysis: Average Range improvement over years #################")
mt.figure(figsize=(10,6))
print("****************************************************")
print("# Filter for arnge>0 to see the actual tech progress")
activeFr = pe[pe['Electric Vehicle Range']>0]
trend = pe.groupby('Model Year')['Electric Vehicle Range'].mean()
trend.plot(kind='line',marker='o',color='forestgreen',linewidth=2)
mt.title('Extra: Average Battery Technology Improvement Over Time (Range in miles)')
mt.ylabel('Average Range (miles)')
mt.grid(True)
mt.show()
print("*****************************************************")
print("             Competitive Analysis: Range Boxplots by top Manufactures")
mt.figure(figsize=(12,6))
top5Com = pe['Make'].value_counts().head(5).index
top5 = pe[pe['Make'].isin(top5Com)]
sns.boxplot(data=top5,x='Make',y='Electric Vehicle Range',palette='coolwarm', hue='Make', legend=False)
mt.title('Extra: Range Comparison of Top 5 Manufacturers (Range in miles)')
mt.show()
print("Geographic Distribution:  Top 10 cities for EV")
mt.figure(figsize=(10,6))
city_counts = pe['City'].value_counts().head(10)

print("# Defined a list of distinct colors for the top cities (e.g., using 'Paired' colormap)")
cities_colors = [mt.cm.Paired(i) for i in range(len(city_counts))]

ax_cities = city_counts.plot(kind='bar', color=cities_colors)
mt.title('Extra: Top 10 Cities with Highest EV Adoption (Number of Registered Vehicles)')
mt.ylabel('Number of Registered Vehicles')
mt.xticks(rotation=90, ha='right')
mt.tight_layout()
mt.show()