# PANDAS (pd) AND DATAFRAME (df) — AI/ML ENGINEERING NOTES

# PART 1 — PANDAS FUNCTIONS (`pd.`)

Pandas (`pd`) is a Python library used for data manipulation and analysis.

These functions are provided directly by the Pandas library.

## A. MUST-LEARN FUNCTIONS

### 1. `pd.read_csv()`

**Purpose:** Read a CSV file and load its data into a DataFrame.

**Syntax:**

```python
df = pd.read_csv("housing.csv")
```

**Operation:**
1. Opens the CSV file.
2. Reads its rows and columns.
3. Creates a DataFrame.
4. Stores the DataFrame in `df`.

### 2. `pd.read_excel()`

**Purpose:** Read an Excel file and load its data into a DataFrame.

**Syntax:**

```python
df = pd.read_excel("housing.xlsx")
```

**Operation:**
1. Opens the Excel file.
2. Reads spreadsheet data.
3. Creates a DataFrame.
4. Stores it in `df`.

### 3. `pd.to_datetime()`

**Purpose:** Convert values into date and time format.

**Syntax:**

```python
df["Date"] = pd.to_datetime(df["Date"])
```

**Operation:**
1. Takes the existing Date column values.
2. Converts them into datetime values.
3. Stores the converted values in the Date column.

**Common parameter:**

```python
df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)
```

- `errors="coerce"` converts invalid dates into `NaT`.

### 4. `pd.to_numeric()`

**Purpose:** Convert values into numerical format.

**Syntax:**

```python
df["Age"] = pd.to_numeric(
    df["Age"],
    errors="coerce"
)
```

**Operation:**
1. Reads values from the Age column.
2. Converts valid values into numbers.
3. Invalid values become `NaN` when `errors="coerce"`.

### 5. `pd.date_range()`

**Purpose:** Generate a sequence of dates.

**Syntax:**

```python
dates = pd.date_range(
    start="2020-01-01",
    end="2020-12-01",
    freq="MS"
)
```

**Operation:**
1. Starts from January 2020.
2. Generates dates at monthly intervals.
3. `MS` means Month Start.
4. Stores the generated dates in `dates`.

### 6. `pd.concat()`

**Purpose:** Combine multiple DataFrames.

**Syntax — Combine rows:**

```python
result = pd.concat(
    [df1, df2],
    axis=0
)
```

**Syntax — Combine columns:**

```python
result = pd.concat(
    [df1, df2],
    axis=1
)
```

**Operation:**
- `axis=0` combines DataFrames vertically (rows).
- `axis=1` combines DataFrames horizontally (columns).

### 7. `pd.merge()`

**Purpose:** Combine DataFrames using common columns or keys.

**Syntax:**

```python
result = pd.merge(
    df1,
    df2,
    on="ID",
    how="inner"
)
```

**Operation:**
1. Finds matching ID values.
2. Combines corresponding records.
3. `how="inner"` keeps only matching records.

**Common join types:**
- `inner` — Only matching records.
- `left` — All records from the left DataFrame.
- `right` — All records from the right DataFrame.
- `outer` — All records from both DataFrames.

### 8. `pd.isna()`

**Purpose:** Identify missing values.

**Syntax:**

```python
missing = pd.isna(df)
```

**Operation:**
1. Checks every cell.
2. Returns `True` for missing values.
3. Returns `False` for available values.

### 9. `pd.notna()`

**Purpose:** Identify non-missing values.

**Syntax:**

```python
valid = pd.notna(df)
```

**Operation:**
1. Checks every cell.
2. Returns `True` for available values.
3. Returns `False` for missing values.

### 10. `pd.get_dummies()`

**Purpose:** Convert categorical data into dummy or one-hot encoded columns.

**Syntax:**

```python
encoded = pd.get_dummies(
    df,
    columns=["City"],
    dtype=int
)
```

**Operation:**
1. Identifies unique categories.
2. Creates separate columns for categories.
3. Represents category membership using 0 and 1.

**Example:**

Original:

| City |
|---|
| Chennai |
| Mumbai |
| Chennai |

After encoding:

| City_Chennai | City_Mumbai |
|---:|---:|
| 1 | 0 |
| 0 | 1 |
| 1 | 0 |

### 11. `pd.cut()`

**Purpose:** Divide numerical values into predefined ranges.

**Syntax:**

```python
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 18, 35, 60, 100],
    labels=["Child", "Young", "Adult", "Senior"]
)
```

**Operation:**
1. Divides Age into specified ranges.
2. Assigns each value to a category.
3. Stores the categories in Age_Group.

### 12. `pd.crosstab()`

**Purpose:** Create a frequency table between categorical variables.

**Syntax:**

```python
result = pd.crosstab(
    df["Gender"],
    df["City"]
)
```

**Operation:**
1. Compares Gender and City.
2. Counts records for each combination.
3. Displays the counts in a table.

## B. USEFUL FUNCTIONS TO LEARN LATER

### 13. `pd.qcut()`

**Purpose:** Divide numerical data into quantile-based groups.

**Syntax:**

```python
df["Group"] = pd.qcut(
    df["Salary"],
    q=4
)
```

**Operation:**
1. Divides numerical values into four groups.
2. Each group contains approximately the same number of observations.

### 14. `pd.to_timedelta()`

**Purpose:** Convert values into time-duration format.

**Syntax:**

```python
df["Duration"] = pd.to_timedelta(
    df["Duration"]
)
```

**Operation:**
1. Reads duration values.
2. Converts them into Pandas timedelta format.
3. Useful for calculating time differences.

### 15. `pd.read_parquet()`

**Purpose:** Read a Parquet file.

**Syntax:**

```python
df = pd.read_parquet("data.parquet")
```

**Operation:**
1. Opens the Parquet file.
2. Reads its structured data.
3. Loads the data into a DataFrame.

### 16. `pd.DataFrame()`

**Purpose:** Create a DataFrame manually.

**Syntax:**

```python
df = pd.DataFrame({
    "Name": ["John", "David"],
    "Age": [25, 30]
})
```

**Operation:**
1. Uses dictionary keys as column names.
2. Uses dictionary values as column data.
3. Creates a DataFrame.

### 17. `pd.Series()`

**Purpose:** Create a one-dimensional labelled data structure.

**Syntax:**

```python
ages = pd.Series([25, 30, 22])
```

**Operation:**
1. Stores a sequence of values.
2. Assigns an index to each value.
3. Creates a Series.

---

# PART 2 — DATAFRAME METHODS AND ATTRIBUTES (`df.`)

A DataFrame is the actual dataset.

We use its methods and attributes to inspect, select, clean, transform and analyse data.

# A. INSPECTING YOUR DATASET

### 1. `df.head()`

**Purpose:** Display the first five rows by default.

**Syntax:**

```python
df.head()
```

**Operation:**
- Displays the first five records.
- Useful for checking dataset structure.

### 2. `df.tail()`

**Purpose:** Display the last five rows by default.

**Syntax:**

```python
df.tail()
```

**Operation:**
- Displays the last five records.
- Useful for checking the end of a dataset.

### 3. `df.info()`

**Purpose:** Display general dataset information.

**Syntax:**

```python
df.info()
```

**Operation:**
- Shows column names.
- Shows non-null counts.
- Shows data types.
- Shows memory usage.

### 4. `df.describe()`

**Purpose:** Generate statistical summaries.

**Syntax:**

```python
df.describe()
```

**Operation:**
- Calculates count.
- Calculates mean.
- Calculates standard deviation.
- Shows minimum and maximum.
- Shows quartiles.

### 5. `df.shape`

**Purpose:** Get the dimensions of a DataFrame.

**Syntax:**

```python
df.shape
```

**Operation:**
- Returns the number of rows and columns.
- Example: `(252, 7)` means 252 rows and 7 columns.

### 6. `df.columns`

**Purpose:** Get all column names.

**Syntax:**

```python
df.columns
```

**Operation:**
- Returns the names of all columns.

### 7. `df.dtypes`

**Purpose:** Check the data types of columns.

**Syntax:**

```python
df.dtypes
```

**Operation:**
- Displays each column's data type.
- Examples: `int64`, `float64`, `object`, `datetime64`.

### 8. `df.index`

**Purpose:** Get information about the DataFrame index.

**Syntax:**

```python
df.index
```

**Operation:**
- Displays index labels.
- Shows the index type and range.

# B. SELECTING AND FILTERING DATA

### 9. `df["Age"]`

**Purpose:** Select one column.

**Syntax:**

```python
ages = df["Age"]
```

**Operation:**
- Returns one Series.
- Contains the Age values.

### 10. `df[["Age", "Salary"]]`

**Purpose:** Select multiple columns.

**Syntax:**

```python
selected = df[["Age", "Salary"]]
```

**Operation:**
- Returns a DataFrame.
- Contains the selected columns.

### 11. `df.loc[]`

**Purpose:** Select rows and columns using labels.

**Syntax:**

```python
selected = df.loc[
    0:4,
    ["Age", "Salary"]
]
```

**Operation:**
- Selects rows using index labels.
- Selects specified columns.
- Label-based selection.
- The ending label is included in a normal label slice.

### 12. `df.iloc[]`

**Purpose:** Select rows and columns using integer positions.

**Syntax:**

```python
selected = df.iloc[
    0:5,
    0:2
]
```

**Operation:**
- Selects rows by position.
- Selects columns by position.
- Position-based selection.
- The stopping position is excluded.

### 13. `df.query()`

**Purpose:** Filter rows using conditions.

**Syntax:**

```python
result = df.query("Age > 25")
```

**Operation:**
1. Checks the Age condition.
2. Keeps rows where Age is greater than 25.
3. Returns the filtered DataFrame.

### 14. `df.isin()`

**Purpose:** Check whether values belong to a specified list.

**Syntax:**

```python
result = df[
    df["City"].isin(["Chennai", "Mumbai"])
]
```

**Operation:**
1. Checks each City value.
2. Identifies Chennai and Mumbai.
3. Keeps matching rows.

# C. CLEANING AND MODIFYING DATA

### 15. `df.isnull()`

**Purpose:** Identify missing values.

**Syntax:**

```python
df.isnull()
```

**Operation:**
- Checks every cell.
- Returns `True` for missing values.
- Equivalent to `df.isna()`.

### 16. `df.notnull()`

**Purpose:** Identify non-missing values.

**Syntax:**

```python
df.notnull()
```

**Operation:**
- Checks every cell.
- Returns `True` for available values.
- Equivalent to `df.notna()`.

### 17. `df.dropna()`

**Purpose:** Remove rows or columns containing missing values.

**Syntax:**

```python
df = df.dropna()
```

**Operation:**
- Removes rows containing missing values by default.
- `axis=1` removes columns containing missing values.

**Remove columns instead:**

```python
df = df.dropna(axis=1)
```

### 18. `df.fillna()`

**Purpose:** Fill missing values.

**Syntax:**

```python
df["Age"] = df["Age"].fillna(
    df["Age"].median()
)
```

**Operation:**
1. Finds missing Age values.
2. Calculates the median Age.
3. Replaces missing values with the median.

**Other common methods:**

```python
df["Age"] = df["Age"].fillna(0)
```

```python
df["Age"] = df["Age"].fillna(
    df["Age"].mean()
)
```

### 19. `df.duplicated()`

**Purpose:** Identify duplicate rows.

**Syntax:**

```python
duplicates = df.duplicated()
```

**Operation:**
- Checks whether rows are duplicated.
- Returns `True` for duplicate occurrences.
- Returns `False` for the first occurrence by default.

### 20. `df.drop_duplicates()`

**Purpose:** Remove duplicate rows.

**Syntax:**

```python
df = df.drop_duplicates()
```

**Operation:**
- Removes duplicate rows.
- Keeps the first occurrence by default.

### 21. `df.drop()`

**Purpose:** Remove rows or columns.

**Syntax — Remove a column:**

```python
df = df.drop(columns=["Age"])
```

**Syntax — Remove multiple columns:**

```python
df = df.drop(
    columns=["Age", "Salary"]
)
```

**Syntax — Remove a row by index label:**

```python
df = df.drop(index=0)
```

**Operation:**
- `columns=` specifies columns to remove.
- `index=` specifies rows to remove.
- Returns a modified DataFrame.

### 22. `df.rename()`

**Purpose:** Rename columns or index labels.

**Syntax:**

```python
df = df.rename(
    columns={"Temp": "Temperature"}
)
```

**Operation:**
1. Finds the existing Temp column.
2. Changes its name to Temperature.
3. Returns the renamed DataFrame.

### 23. `df.astype()`

**Purpose:** Change data types.

**Syntax:**

```python
df["Age"] = df["Age"].astype(int)
```

**Operation:**
- Converts Age values into integers.
- Raises an error if values cannot be converted.

**Convert multiple columns:**

```python
df = df.astype({
    "Age": "int64",
    "Salary": "float64"
})
```

### 24. `df.replace()`

**Purpose:** Replace specific values.

**Syntax:**

```python
df["Gender"] = df["Gender"].replace({
    "M": "Male",
    "F": "Female"
})
```

**Operation:**
- Finds matching values.
- Replaces M with Male.
- Replaces F with Female.

### 25. `df.sort_values()`

**Purpose:** Sort rows using column values.

**Syntax — Ascending order:**

```python
df = df.sort_values("Age")
```

**Syntax — Descending order:**

```python
df = df.sort_values(
    "Age",
    ascending=False
)
```

**Operation:**
- Sorts rows according to Age.
- `ascending=True` means smallest to largest.
- `ascending=False` means largest to smallest.

### 26. `df.sort_index()`

**Purpose:** Sort rows using index labels.

**Syntax:**

```python
df = df.sort_index()
```

**Operation:**
- Sorts the DataFrame using its index.
- Useful after setting a date or other index.

### 27. `df.set_index()`

**Purpose:** Make an existing column the DataFrame index.

**Syntax:**

```python
df = df.set_index("Date")
```

**Operation:**
1. Takes Date from the columns.
2. Makes Date the index.
3. Useful for time-series datasets.

### 28. `df.reset_index()`

**Purpose:** Reset the existing index.

**Syntax:**

```python
df = df.reset_index(drop=True)
```

**Operation:**
- Replaces the current index with a default integer index.
- `drop=True` prevents the old index from becoming a column.

### 29. `df.copy()`

**Purpose:** Create an independent copy of a DataFrame.

**Syntax:**

```python
df_copy = df.copy()
```

**Operation:**
- Creates a separate DataFrame.
- Changes to the copied DataFrame do not modify the original through ordinary data operations.

# D. DATA ANALYSIS AND TRANSFORMATION

### 30. `df.value_counts()`

**Purpose:** Count how many times each unique row combination appears.

**Syntax — Series:**

```python
df["City"].value_counts()
```

**Syntax — DataFrame:**

```python
df.value_counts()
```

**Operation:**
- Counts each unique value in a Series.
- For a DataFrame, counts unique row combinations.
- Excludes missing values by default.

### 31. `df.groupby()`

**Purpose:** Group rows based on common values.

**Syntax:**

```python
result = df.groupby("City")["Salary"].mean()
```

**Operation:**
1. Groups records by City.
2. Selects Salary.
3. Calculates average salary for each city.

**Another example:**

```python
result = df.groupby("City")["Salary"].sum()
```

This calculates the total salary for each city.

### 32. `df.agg()`

**Purpose:** Perform one or more aggregation operations.

**Syntax:**

```python
result = df.agg({
    "Age": ["mean", "min", "max"],
    "Salary": ["mean", "sum"]
})
```

**Operation:**
- Calculates multiple statistics.
- Applies different aggregations to different columns.
- Useful for dataset summaries.

### 33. `df.apply()`

**Purpose:** Apply a function along rows or columns.

**Syntax — Apply to a Series:**

```python
df["Age_Doubled"] = df["Age"].apply(
    lambda x: x * 2
)
```

**Syntax — Apply to DataFrame columns:**

```python
result = df[["Age", "Salary"]].apply(
    lambda column: column.mean()
)
```

**Operation:**
- Applies a function to each Series value in the first example.
- Applies a function to each selected column in the second example.
- Useful for custom transformations.

### 34. `Series.map()`

**Purpose:** Transform or map individual values in a Series.

**Syntax:**

```python
df["Gender"] = df["Gender"].map({
    "M": 1,
    "F": 0
})
```

**Operation:**
- Maps M to 1.
- Maps F to 0.
- Unmapped values become missing values.

**Important:** `map()` is commonly used on an individual Series such as `df["Gender"]`, not as a standard DataFrame method in older Pandas versions.

### 35. `df.merge()`

**Purpose:** Combine two DataFrames using common columns or keys.

**Syntax:**

```python
result = df1.merge(
    df2,
    on="ID",
    how="inner"
)
```

**Operation:**
1. Finds matching IDs.
2. Combines corresponding records.
3. Supports inner, left, right and outer joins.

### 36. `df.join()`

**Purpose:** Combine DataFrames using their indexes by default.

**Syntax:**

```python
result = df1.join(
    df2,
    how="left"
)
```

**Operation:**
- Matches index labels.
- Combines corresponding columns.
- Keeps all left DataFrame rows by default.

### 37. `df.pivot_table()`

**Purpose:** Create summarized tables from data.

**Syntax:**

```python
result = df.pivot_table(
    values="Salary",
    index="City",
    aggfunc="mean"
)
```

**Operation:**
1. Groups Salary by City.
2. Calculates the average.
3. Displays the result as a pivot table.

### 38. `df.sample()`

**Purpose:** Randomly select rows.

**Syntax:**

```python
sample_data = df.sample(
    n=10,
    random_state=42
)
```

**Operation:**
- Randomly selects 10 rows.
- `random_state` makes the random selection reproducible.

### 39. `df.corr()`

**Purpose:** Calculate correlations between numerical columns.

**Syntax:**

```python
correlation = df.corr(
    numeric_only=True
)
```

**Operation:**
- Measures relationships between numerical variables.
- Produces correlation values from -1 to +1.

**Interpretation:**
- +1: Perfect positive correlation.
- 0: No linear correlation.
- -1: Perfect negative correlation.

### 40. `df.nunique()`

**Purpose:** Count distinct values.

**Syntax:**

```python
df.nunique()
```

**Operation:**
- Counts unique values in each column.
- Excludes missing values by default.

**For one column:**

```python
df["City"].nunique()
```

### 41. `df.sum()`

**Purpose:** Calculate sums.

**Syntax:**

```python
total = df["Salary"].sum()
```

**Operation:**
- Adds all available numerical values.
- Returns the total.

### 42. `df.mean()`

**Purpose:** Calculate averages.

**Syntax:**

```python
average = df["Age"].mean()
```

**Operation:**
1. Adds available numerical values.
2. Divides by the number of valid values.
3. Returns the average.

### 43. `df.min()`

**Purpose:** Find minimum values.

**Syntax:**

```python
minimum = df["Age"].min()
```

**Operation:**
- Finds the smallest Age value.

### 44. `df.max()`

**Purpose:** Find maximum values.

**Syntax:**

```python
maximum = df["Age"].max()
```

**Operation:**
- Finds the largest Age value.

# E. SAVING DATA

### 45. `df.to_csv()`

**Purpose:** Save a DataFrame as a CSV file.

**Syntax:**

```python
df.to_csv(
    "processed_data.csv",
    index=False
)
```

**Operation:**
- Exports DataFrame data into a CSV file.
- `index=False` prevents exporting the index as an extra column.

### 46. `df.to_excel()`

**Purpose:** Save a DataFrame as an Excel file.

**Syntax:**

```python
df.to_excel(
    "processed_data.xlsx",
    index=False
)
```

**Operation:**
- Exports data into an Excel spreadsheet.
- `index=False` prevents exporting the index.

### 47. `df.to_parquet()`

**Purpose:** Save a DataFrame as a Parquet file.

**Syntax:**

```python
df.to_parquet(
    "processed_data.parquet",
    index=False
)
```

**Operation:**
- Saves data in columnar Parquet format.
- Useful for efficient storage and data processing.

---

# PART 3 — IMPORTANT PYTHON AND PANDAS SYNTAX DISTINCTIONS

## 1. `pd.function()` versus `df.method()`

**Pandas library function:**

```python
pd.to_datetime(df["Date"])
```

- `pd.to_datetime()` is a function provided by Pandas.
- `df["Date"]` supplies the actual column values.

**DataFrame method:**

```python
df.sort_values("Date")
```

- `sort_values()` is a method belonging to the DataFrame.
- `"Date"` tells it which column to sort by.

## 2. Single brackets versus double brackets

**Single brackets:**

```python
df["Age"]
```

- Returns one Series.

**Double brackets:**

```python
df[["Age"]]
```

- Returns a one-column DataFrame.

**Multiple columns:**

```python
df[["Age", "Salary"]]
```

- Returns a DataFrame containing two columns.

## 3. Assignment versus returning a result

**With assignment:**

```python
df = df.drop(columns=["Age"])
```

- Calls the drop method.
- Stores the returned DataFrame back in `df`.

**Without assignment:**

```python
df.drop(columns=["Age"])
```

- Returns a DataFrame without Age.
- Does not update the original `df` variable.

## 4. Method versus attribute

**Method:**

```python
df.head()
```

- Uses parentheses.
- Performs an operation.

**Attribute:**

```python
df.shape
df.columns
df.dtypes
```

- Does not use parentheses.
- Provides information about the DataFrame.

## 5. Column name versus column values

**Column name:**

```python
df.sort_values("Age")
```

- `"Age"` identifies the column.

**Actual column values:**

```python
df["Age"]
```

- Returns the values inside the Age column.

---

# PART 4 — IMPORTANT AI/ML DATA PREPROCESSING REMINDERS

## 1. Avoid data leakage

Never fit preprocessing operations on the complete dataset before splitting training and testing data.

**Correct scaling workflow:**

```python
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Operation:**
- Learns scaling parameters from training data.
- Applies the same parameters to training and testing data.
- Prevents information from the test dataset leaking into training.

## 2. Handle missing values carefully

```python
df["Age"] = df["Age"].fillna(
    df["Age"].median()
)
```

- Identifies missing Age values.
- Calculates the median.
- Replaces missing values.

For ML training, learn the median from training data and reuse it for validation and test data.

## 3. Preserve chronological order in time-series datasets

```python
df = df.set_index("Date").sort_index()
```

- Makes Date the index.
- Sorts observations chronologically.

When splitting time-series data, avoid randomly shuffling observations.

## 4. Check duplicate records

```python
df.duplicated().sum()
```

- Identifies duplicate rows.
- Counts duplicate occurrences.

Do not automatically delete duplicate timestamps without checking whether multiple observations at the same time are legitimate.

## 5. Separate input features and target

```python
features = ["Temperature", "Humidity", "Rainfall"]

X = df[features].copy()

y = df["Target"].copy()
```

- `X` contains input features.
- `y` contains the target variable.
- `.copy()` creates separate DataFrame or Series objects.

## 6. Save processed datasets

```python
df.to_parquet(
    "processed_data.parquet",
    index=False
)
```

- Saves the processed dataset.
- Parquet is useful for efficient storage and loading of structured datasets.

---

# PART 5 — LEARNING PRIORITY

## Priority 1: Learn thoroughly

- `pd.read_csv()`
- `pd.to_datetime()`
- `pd.to_numeric()`
- `pd.concat()`
- `pd.merge()`
- `pd.get_dummies()`
- `df.head()`
- `df.tail()`
- `df.info()`
- `df.describe()`
- `df.shape`
- `df.columns`
- `df.dtypes`
- Column selection
- `df.loc[]`
- `df.iloc[]`
- `df.query()`
- `df.isnull()`
- `df.dropna()`
- `df.fillna()`
- `df.duplicated()`
- `df.drop_duplicates()`
- `df.drop()`
- `df.rename()`
- `df.astype()`
- `df.replace()`
- `df.sort_values()`
- `df.set_index()`
- `df.reset_index()`
- `df.groupby()`
- `df.apply()`
- `Series.map()`
- `df.corr()`

## Priority 2: Understand and practise

- `pd.date_range()`
- `pd.isna()`
- `pd.notna()`
- `pd.cut()`
- `pd.crosstab()`
- `pd.qcut()`
- `pd.to_timedelta()`
- `pd.DataFrame()`
- `pd.Series()`
- `df.sort_index()`
- `df.copy()`
- `df.value_counts()`
- `df.agg()`
- `df.join()`
- `df.pivot_table()`
- `df.sample()`
- `df.nunique()`
- `df.sum()`
- `df.mean()`
- `df.min()`
- `df.max()`

## Priority 3: Learn when needed

- `pd.read_excel()`
- `pd.read_parquet()`
- `df.to_csv()`
- `df.to_excel()`
- `df.to_parquet()`

---

# FINAL NOTE

You do not need to memorise every parameter of every Pandas function.

Your goal as an AI/ML engineer is to:

1. Understand what each operation does.
2. Understand what input it accepts.
3. Understand what output it produces.
4. Know when to use it.
5. Be able to combine these operations to preprocess real datasets.

Use documentation whenever you need to check unfamiliar parameters or advanced functionality.
