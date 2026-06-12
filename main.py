import pandas as pd

# Load data
df = pd.read_csv("data/uber.csv")

# -----------------------------
# BASIC DATA INSPECTION
# -----------------------------
print("Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# -----------------------------
# REMOVE DUPLICATES
# -----------------------------
df = df.drop_duplicates()

# -----------------------------
# CONVERT DATE COLUMNS
# -----------------------------
df['START_DATE'] = pd.to_datetime(df['START_DATE'], errors='coerce')
df['END_DATE'] = pd.to_datetime(df['END_DATE'], errors='coerce')

# -----------------------------
# HANDLE MISSING VALUES
# -----------------------------
df['PURPOSE'] = df['PURPOSE'].fillna('Unknown')
df['CATEGORY'] = df['CATEGORY'].fillna('Unknown')

# Remove rows where dates are missing
df = df.dropna(subset=['START_DATE', 'END_DATE'])

# -----------------------------
# CREATE NEW FEATURES
# -----------------------------
df['YEAR'] = df['START_DATE'].dt.year
df['MONTH'] = df['START_DATE'].dt.month
df['MONTH_NAME'] = df['START_DATE'].dt.month_name()

df['DAY'] = df['START_DATE'].dt.day
df['WEEKDAY'] = df['START_DATE'].dt.day_name()

df['HOUR'] = df['START_DATE'].dt.hour

# -----------------------------
# TRIP DURATION
# -----------------------------
df['TRIP_DURATION_MIN'] = (
    df['END_DATE'] - df['START_DATE']
).dt.total_seconds() / 60

# -----------------------------
# CHECK CLEANED DATA
# -----------------------------
print("\nCleaned Shape:", df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

print("\nFirst 5 Rows:")
print(df.head())

# -----------------------------
# SAVE CLEANED DATA
# -----------------------------
df.to_csv("cleaned_uber.csv", index=False)

print("\nCleaned dataset saved as cleaned_uber.csv")
print(df['CATEGORY'].value_counts())

print(df['PURPOSE'].value_counts().head(10))

print(df['START'].value_counts().head(10))

print(df['STOP'].value_counts().head(10))

print(df['CATEGORY'].value_counts())

print(df['PURPOSE'].value_counts())

import matplotlib.pyplot as plt

df['PURPOSE'].value_counts().head(10).plot(kind='bar')

plt.title('Top 10 Trip Purposes')
plt.xlabel('Purpose')
plt.ylabel('Number of Trips')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

monthly_trips = df.groupby('MONTH_NAME').size()

print(monthly_trips)

monthly_trips.plot(kind='bar')

plt.title('Trips by Month')
plt.xlabel('Month')
plt.ylabel('Trips')
plt.show()

weekday_trips = df['WEEKDAY'].value_counts()

print(weekday_trips)

weekday_trips.plot(kind='bar')

plt.title('Trips by Weekday')
plt.xlabel('Weekday')
plt.ylabel('Trips')
plt.show()

hourly_trips = df['HOUR'].value_counts().sort_index()

print(hourly_trips)

hourly_trips.plot(kind='line', marker='o')

plt.title('Trips by Hour')
plt.xlabel('Hour')
plt.ylabel('Trips')
plt.grid(True)
plt.show()

print(df['MILES'].describe())

plt.hist(df['MILES'], bins=30)

plt.title('Trip Distance Distribution')
plt.xlabel('Miles')
plt.ylabel('Frequency')
plt.show()

top_start = df['START'].value_counts().head(10)

print(top_start)

top_start.plot(kind='bar')

plt.title('Top 10 Starting Locations')
plt.xlabel('Location')
plt.ylabel('Trips')
plt.xticks(rotation=45)
plt.show()

top_stop = df['STOP'].value_counts().head(10)

print(top_stop)

top_stop.plot(kind='bar')

plt.title('Top 10 Destinations')
plt.xlabel('Location')
plt.ylabel('Trips')
plt.xticks(rotation=45)
plt.show()

longest_trips = df[['START','STOP','MILES']].sort_values(
    by='MILES',
    ascending=False
)

print(longest_trips.head(10))

df['ROUTE'] = df['START'] + " → " + df['STOP']

top_routes = df['ROUTE'].value_counts().head(10)

print(top_routes)

top_routes.plot(kind='bar')

plt.title('Top 10 Routes')
plt.xlabel('Route')
plt.ylabel('Trips')
plt.xticks(rotation=60)

plt.tight_layout()
plt.show()

print(df['TRIP_DURATION_MIN'].describe())

plt.hist(df['TRIP_DURATION_MIN'], bins=30)

plt.title('Trip Duration Distribution')
plt.xlabel('Duration (Minutes)')
plt.ylabel('Frequency')

plt.show()

df.to_csv("cleaned_uber_final.csv", index=False)


