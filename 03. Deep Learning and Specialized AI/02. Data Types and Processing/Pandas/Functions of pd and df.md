# PANDAS (pd) AND DATAFRAME (df) — AI/ML ENGINEERING NOTES

# PART 1 — PANDAS FUNCTIONS (`pd.`)

Pandas (`pd`) is a Python library used for data manipulation and analysis.

These functions are provided by the Pandas library.

## A. MUST-LEARN FUNCTIONS

### 1. `pd.read_csv()`

**Purpose:** Read a CSV file and load its data into a DataFrame.

**Syntax:**

```python
df = pd.read_csv("housing.csv")
```

**Before operation — housing.csv**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |

**After operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |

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

**Before operation — housing.xlsx**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**After operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**Operation:**
1. Opens the Excel file.
2. Reads spreadsheet data.
3. Creates a DataFrame.
4. Stores it in `df`.

### 3. `pd.to_datetime()`

**Purpose:** Convert values into date and time format.

**Before operation — df**

| Date |
|---|
| 2020-01-01 |
| 2020-02-01 |
| 2020-03-01 |

**Syntax:**

```python
df["Date"] = pd.to_datetime(df["Date"])
```

**After operation — df**

| Date |
|---|
| 2020-01-01 00:00:00 |
| 2020-02-01 00:00:00 |
| 2020-03-01 00:00:00 |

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

**Before operation — df**

| Age |
|---|
| 25 |
| 30 |
| Unknown |
| 22 |

**Syntax:**

```python
df["Age"] = pd.to_numeric(
    df["Age"],
    errors="coerce"
)
```

**After operation — df**

| Age |
|---:|
| 25 |
| 30 |
| NaN |
| 22 |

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

**Before operation:**

No date sequence is supplied. We specify the starting date, ending date and frequency.

**After operation — dates**

```text
DatetimeIndex([
    '2020-01-01',
    '2020-02-01',
    '2020-03-01',
    '2020-04-01',
    '2020-05-01',
    '2020-06-01',
    '2020-07-01',
    '2020-08-01',
    '2020-09-01',
    '2020-10-01',
    '2020-11-01',
    '2020-12-01'
])
```

**Operation:**
1. `pd.date_range()` generates dates.
2. `start` specifies the first date.
3. `end` specifies the last date.
4. `freq="MS"` generates dates at the start of each month.
5. `dates =` stores the generated sequence in a variable.

**Important:** This creates a `DatetimeIndex` object, not a DataFrame or a new DataFrame column.

To create a DataFrame column:

```python
df["Date"] = dates
```

### 6. `pd.concat()`

**Purpose:** Combine multiple DataFrames vertically or horizontally.

**Example 1 — Combine rows**

**Before operation — df1**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**Before operation — df2**

| Name | Age |
|---|---:|
| Sam | 22 |
| Peter | 28 |

**Syntax:**

```python
result = pd.concat(
    [df1, df2],
    axis=0,
    ignore_index=True
)
```

**After operation — result**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |
| Peter | 28 |

**Operation:**
1. Takes df1 and df2.
2. Places df2 below df1.
3. Combines their rows.
4. `axis=0` means vertical combination.
5. `ignore_index=True` generates a new index.

**Example 2 — Combine columns**

**Before operation — df1**

| Name |
|---|
| John |
| David |

**Before operation — df2**

| Age |
|---:|
| 25 |
| 30 |

**Syntax:**

```python
result = pd.concat(
    [df1, df2],
    axis=1
)
```

**After operation — result**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**Operation:**
1. Takes df1 and df2.
2. Places df2 beside df1.
3. Combines their columns.
4. `axis=1` means horizontal combination.
5. Rows are aligned using index labels.

### 7. `pd.merge()`

**Purpose:** Combine DataFrames using a common column or key.

**Before operation — df1 (Student information)**

| ID | Name |
|---:|---|
| 1 | John |
| 2 | David |
| 3 | Sam |

**Before operation — df2 (Student marks)**

| ID | Marks |
|---:|---:|
| 1 | 85 |
| 2 | 90 |
| 4 | 75 |

**Syntax:**

```python
result = pd.merge(
    df1,
    df2,
    on="ID",
    how="inner"
)
```

**After operation — result**

| ID | Name | Marks |
|---:|---|---:|
| 1 | John | 85 |
| 2 | David | 90 |

**Operation:**
1. Takes df1 and df2.
2. Checks the ID column in both DataFrames.
3. Finds matching IDs.
4. Combines corresponding records.
5. `on="ID"` specifies the common column.
6. `how="inner"` keeps only matching IDs.

**Common join types**

**Inner merge:**

```python
result = pd.merge(
    df1,
    df2,
    on="ID",
    how="inner"
)
```

| ID | Name | Marks |
|---:|---|---:|
| 1 | John | 85 |
| 2 | David | 90 |

Only matching IDs.

**Left merge:**

```python
result = pd.merge(
    df1,
    df2,
    on="ID",
    how="left"
)
```

| ID | Name | Marks |
|---:|---|---:|
| 1 | John | 85 |
| 2 | David | 90 |
| 3 | Sam | NaN |

All records from df1.

**Right merge:**

```python
result = pd.merge(
    df1,
    df2,
    on="ID",
    how="right"
)
```

| ID | Name | Marks |
|---:|---|---:|
| 1 | John | 85 |
| 2 | David | 90 |
| 4 | NaN | 75 |

All records from df2.

**Outer merge:**

```python
result = pd.merge(
    df1,
    df2,
    on="ID",
    how="outer"
)
```

| ID | Name | Marks |
|---:|---|---:|
| 1 | John | 85 |
| 2 | David | 90 |
| 3 | Sam | NaN |
| 4 | NaN | 75 |

All records from both DataFrames.

**Important difference:**

| `pd.concat()` | `pd.merge()` |
|---|---|
| Combines rows or columns. | Combines records using matching keys. |
| Uses `axis=0` or `axis=1`. | Uses `on` and `how`. |
| Does not require a common column. | Usually requires a common key. |

### 8. `pd.isna()`

**Purpose:** Identify missing values.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | NaN |
| Sam | 22 |

**Syntax:**

```python
missing = pd.isna(df)
```

**After operation — missing**

| Name | Age |
|---|---|
| False | False |
| False | True |
| False | False |

**Operation:**
1. Checks every cell.
2. Returns `True` for missing values.
3. Returns `False` for available values.

### 9. `pd.notna()`

**Purpose:** Identify non-missing values.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | NaN |
| Sam | 22 |

**Syntax:**

```python
valid = pd.notna(df)
```

**After operation — valid**

| Name | Age |
|---|---|
| True | True |
| True | False |
| True | True |

**Operation:**
1. Checks every cell.
2. Returns `True` for available values.
3. Returns `False` for missing values.

### 10. `pd.get_dummies()`

**Purpose:** Convert categorical data into dummy or one-hot encoded columns.

**Before operation — df**

| City |
|---|
| Chennai |
| Mumbai |
| Chennai |

**Syntax:**

```python
encoded = pd.get_dummies(
    df,
    columns=["City"],
    dtype=int
)
```

**After operation — encoded**

| City_Chennai | City_Mumbai |
|---:|---:|
| 1 | 0 |
| 0 | 1 |
| 1 | 0 |

**Operation:**
1. Identifies unique categories.
2. Creates separate columns for categories.
3. Represents category membership using 0 and 1.

### 11. `pd.cut()`

**Purpose:** Divide numerical values into predefined ranges.

**Before operation — df**

| Age |
|---:|
| 10 |
| 25 |
| 45 |
| 70 |

**Syntax:**

```python
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 18, 35, 60, 100],
    labels=["Child", "Young", "Adult", "Senior"]
)
```

**After operation — df**

| Age | Age_Group |
|---:|---|
| 10 | Child |
| 25 | Young |
| 45 | Adult |
| 70 | Senior |

**Operation:**
1. Divides Age into specified ranges.
2. Assigns each value to a category.
3. Creates the Age_Group column.
4. Stores the category for each row.

### 12. `pd.crosstab()`

**Purpose:** Create a frequency table between categorical variables.

**Before operation — df**

| Gender | City |
|---|---|
| Male | Chennai |
| Female | Mumbai |
| Male | Chennai |
| Female | Chennai |
| Male | Mumbai |

**Syntax:**

```python
result = pd.crosstab(
    df["Gender"],
    df["City"]
)
```

**After operation — result**

| Gender | Chennai | Mumbai |
|---|---:|---:|
| Female | 1 | 1 |
| Male | 2 | 1 |

**Operation:**
1. Takes Gender and City.
2. Compares their category combinations.
3. Counts how many records belong to each combination.
4. Displays the counts in a frequency table.

## B. USEFUL FUNCTIONS TO LEARN LATER

### 13. `pd.qcut()`

**Purpose:** Divide numerical data into quantile-based groups.

**Before operation — df**

| Salary |
|---:|
| 10000 |
| 20000 |
| 30000 |
| 40000 |
| 50000 |
| 60000 |
| 70000 |
| 80000 |

**Syntax:**

```python
df["Group"] = pd.qcut(
    df["Salary"],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)
```

**After operation — df**

| Salary | Group |
|---:|---|
| 10000 | Q1 |
| 20000 | Q1 |
| 30000 | Q2 |
| 40000 | Q2 |
| 50000 | Q3 |
| 60000 | Q3 |
| 70000 | Q4 |
| 80000 | Q4 |

**Operation:**
1. Divides numerical values into four quantile groups.
2. Each group contains approximately the same number of observations.
3. Assigns a group label to each value.

### 14. `pd.to_timedelta()`

**Purpose:** Convert values into time-duration format.

**Before operation — df**

| Duration |
|---|
| 01:30:00 |
| 02:15:00 |
| 00:45:00 |

**Syntax:**

```python
df["Duration"] = pd.to_timedelta(
    df["Duration"]
)
```

**After operation — df**

| Duration |
|---|
| 0 days 01:30:00 |
| 0 days 02:15:00 |
| 0 days 00:45:00 |

**Operation:**
1. Reads duration values.
2. Converts them into Pandas timedelta format.
3. Makes time-duration calculations possible.

### 15. `pd.read_parquet()`

**Purpose:** Read a Parquet file.

**Before operation:**

A file named `data.parquet` exists on disk.

**Syntax:**

```python
df = pd.read_parquet("data.parquet")
```

**After operation — df**

The file's stored rows and columns are loaded into a DataFrame.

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

**After operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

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

**After operation — ages**

| Index | Value |
|---:|---:|
| 0 | 25 |
| 1 | 30 |
| 2 | 22 |

**Operation:**
1. Stores a sequence of values.
2. Assigns an index to each value.
3. Creates a Series.

---

# PART 2 — DATAFRAME METHODS AND ATTRIBUTES (`df.`)

A DataFrame is the actual dataset.

We use its methods and attributes to inspect, select, clean, transform and analyse data.

## A. INSPECTING YOUR DATASET

### 1. `df.head()`

**Purpose:** Display the first five rows by default.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |
| Peter | 28 |
| Alex | 35 |
| Mike | 40 |

**Syntax:**

```python
df.head()
```

**After operation**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |
| Peter | 28 |
| Alex | 35 |

**Operation:**
- Displays the first five records.
- Useful for checking dataset structure.

### 2. `df.tail()`

**Purpose:** Display the last five rows by default.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |
| Peter | 28 |
| Alex | 35 |
| Mike | 40 |

**Syntax:**

```python
df.tail()
```

**After operation**

| Name | Age |
|---|---:|
| David | 30 |
| Sam | 22 |
| Peter | 28 |
| Alex | 35 |
| Mike | 40 |

**Operation:**
- Displays the last five records.
- Useful for checking the end of a dataset.

### 3. `df.info()`

**Purpose:** Display general dataset information.

**Syntax:**

```python
df.info()
```

**Example output:**

```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 3 entries, 0 to 2
Data columns (total 2 columns):
 #   Column  Non-Null Count  Dtype
---  ------  --------------  -----
 0   Name    3 non-null      object
 1   Age     3 non-null      int64
```

**Operation:**
- Shows column names.
- Shows non-null counts.
- Shows data types.
- Shows memory usage.

### 4. `df.describe()`

**Purpose:** Generate statistical summaries.

**Before operation — df**

| Age |
|---:|
| 10 |
| 20 |
| 30 |
| 40 |
| 50 |

**Syntax:**

```python
df.describe()
```

**After operation — example output**

| Statistic | Age |
|---|---:|
| count | 5 |
| mean | 30 |
| std | 15.81 |
| min | 10 |
| 25% | 20 |
| 50% | 30 |
| 75% | 40 |
| max | 50 |

**Operation:**
- Calculates count.
- Calculates mean.
- Calculates standard deviation.
- Shows minimum and maximum.
- Shows quartiles.

### 5. `df.shape`

**Purpose:** Get the dimensions of a DataFrame.

**Before operation — df**

| Name | Age | Salary |
|---|---:|---:|
| John | 25 | 30000 |
| David | 30 | 40000 |
| Sam | 22 | 25000 |

**Syntax:**

```python
df.shape
```

**After operation:**

```text
(3, 3)
```

**Operation:**
- Returns the number of rows and columns.
- First value = rows.
- Second value = columns.

### 6. `df.columns`

**Purpose:** Get all column names.

**Before operation — df**

| Name | Age | Salary |
|---|---:|---:|
| John | 25 | 30000 |

**Syntax:**

```python
df.columns
```

**After operation:**

```text
Index(['Name', 'Age', 'Salary'], dtype='object')
```

**Operation:**
- Returns the names of all columns.

### 7. `df.dtypes`

**Purpose:** Check the data types of columns.

**Before operation — df**

| Name | Age | Salary |
|---|---:|---:|
| John | 25 | 30000.5 |

**Syntax:**

```python
df.dtypes
```

**After operation:**

```text
Name       object
Age         int64
Salary    float64
dtype: object
```

**Operation:**
- Displays each column's data type.
- Examples: `int64`, `float64`, `object`, `datetime64`.

### 8. `df.index`

**Purpose:** Get information about the DataFrame index.

**Before operation — df**

| Index | Name | Age |
|---:|---|---:|
| 0 | John | 25 |
| 1 | David | 30 |
| 2 | Sam | 22 |

**Syntax:**

```python
df.index
```

**After operation:**

```text
RangeIndex(start=0, stop=3, step=1)
```

**Operation:**
- Displays index labels.
- Shows the index type and range.

## B. SELECTING AND FILTERING DATA

### 9. `df["Age"]`

**Purpose:** Select one column.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |

**Syntax:**

```python
ages = df["Age"]
```

**After operation — ages**

| Index | Age |
|---:|---:|
| 0 | 25 |
| 1 | 30 |
| 2 | 22 |

**Operation:**
- Selects the Age column.
- Returns one Series.
- Contains the Age values.

### 10. `df[["Age", "Salary"]]`

**Purpose:** Select multiple columns.

**Before operation — df**

| Name | Age | Salary |
|---|---:|---:|
| John | 25 | 30000 |
| David | 30 | 40000 |
| Sam | 22 | 25000 |

**Syntax:**

```python
selected = df[["Age", "Salary"]]
```

**After operation — selected**

| Age | Salary |
|---:|---:|
| 25 | 30000 |
| 30 | 40000 |
| 22 | 25000 |

**Operation:**
- Selects Age and Salary.
- Returns a DataFrame.
- Contains only the selected columns.

### 11. `df.loc[]`

**Purpose:** Select rows and columns using labels.

**Before operation — df**

| Index | Name | Age | Salary |
|---:|---|---:|---:|
| 0 | John | 25 | 30000 |
| 1 | David | 30 | 40000 |
| 2 | Sam | 22 | 25000 |
| 3 | Peter | 28 | 35000 |
| 4 | Alex | 35 | 45000 |

**Syntax:**

```python
selected = df.loc[
    0:2,
    ["Name", "Age"]
]
```

**After operation — selected**

| Index | Name | Age |
|---:|---|---:|
| 0 | John | 25 |
| 1 | David | 30 |
| 2 | Sam | 22 |

**Operation:**
- Selects rows using index labels.
- Selects specified columns.
- Label-based selection.
- Ending label is included in a normal label slice.

### 12. `df.iloc[]`

**Purpose:** Select rows and columns using integer positions.

**Before operation — df**

| Index | Name | Age | Salary |
|---:|---|---:|---:|
| 0 | John | 25 | 30000 |
| 1 | David | 30 | 40000 |
| 2 | Sam | 22 | 25000 |
| 3 | Peter | 28 | 35000 |
| 4 | Alex | 35 | 45000 |

**Syntax:**

```python
selected = df.iloc[
    0:3,
    0:2
]
```

**After operation — selected**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |

**Operation:**
- Selects rows by position.
- Selects columns by position.
- Position-based selection.
- The stopping position is excluded.

### 13. `df.query()`

**Purpose:** Filter rows using conditions.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |
| Peter | 28 |

**Syntax:**

```python
result = df.query("Age > 25")
```

**After operation — result**

| Name | Age |
|---|---:|
| David | 30 |
| Peter | 28 |

**Operation:**
1. Checks the Age condition.
2. Keeps rows where Age is greater than 25.
3. Returns the filtered DataFrame.

### 14. `df.isin()`

**Purpose:** Check whether values belong to a specified list.

**Before operation — df**

| Name | City |
|---|---|
| John | Chennai |
| David | Mumbai |
| Sam | Delhi |
| Peter | Chennai |

**Syntax:**

```python
result = df[
    df["City"].isin(["Chennai", "Mumbai"])
]
```

**After operation — result**

| Name | City |
|---|---|
| John | Chennai |
| David | Mumbai |
| Peter | Chennai |

**Operation:**
1. Checks each City value.
2. Identifies Chennai and Mumbai.
3. Keeps matching rows.

## C. CLEANING AND MODIFYING DATA

### 15. `df.isnull()`

**Purpose:** Identify missing values.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | NaN |
| Sam | 22 |

**Syntax:**

```python
df.isnull()
```

**After operation**

| Name | Age |
|---|---|
| False | False |
| False | True |
| False | False |

**Operation:**
- Checks every cell.
- Returns `True` for missing values.
- Equivalent to `df.isna()`.

### 16. `df.notnull()`

**Purpose:** Identify non-missing values.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | NaN |
| Sam | 22 |

**Syntax:**

```python
df.notnull()
```

**After operation**

| Name | Age |
|---|---|
| True | True |
| True | False |
| True | True |

**Operation:**
- Checks every cell.
- Returns `True` for available values.
- Equivalent to `df.notna()`.

### 17. `df.dropna()`

**Purpose:** Remove rows or columns containing missing values.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | NaN |
| Sam | 22 |

**Syntax:**

```python
df = df.dropna()
```

**After operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| Sam | 22 |

**Operation:**
- Removes rows containing missing values by default.
- `axis=1` removes columns containing missing values.

**Remove columns instead:**

```python
df = df.dropna(axis=1)
```

### 18. `df.fillna()`

**Purpose:** Fill missing values.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 20 |
| David | NaN |
| Sam | 30 |

**Syntax:**

```python
df["Age"] = df["Age"].fillna(
    df["Age"].median()
)
```

**After operation — df**

| Name | Age |
|---|---:|
| John | 20 |
| David | 25 |
| Sam | 30 |

**Operation:**
1. Finds missing Age values.
2. Calculates the median Age.
3. Replaces missing values with the median.

**Other common methods:**

```python
df["Age"] = df["Age"].fillna(0)
```

Replaces missing values with zero.

```python
df["Age"] = df["Age"].fillna(
    df["Age"].mean()
)
```

Replaces missing values with the mean.

### 19. `df.duplicated()`

**Purpose:** Identify duplicate rows.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| John | 25 |
| Sam | 22 |

**Syntax:**

```python
duplicates = df.duplicated()
```

**After operation — duplicates**

| Index | Result |
|---:|---|
| 0 | False |
| 1 | False |
| 2 | True |
| 3 | False |

**Operation:**
- Checks whether rows are duplicated.
- Returns `True` for duplicate occurrences.
- Returns `False` for the first occurrence by default.

### 20. `df.drop_duplicates()`

**Purpose:** Remove duplicate rows.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| John | 25 |
| Sam | 22 |

**Syntax:**

```python
df = df.drop_duplicates()
```

**After operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |

**Operation:**
- Removes duplicate rows.
- Keeps the first occurrence by default.

### 21. `df.drop()`

**Purpose:** Remove rows or columns.

**Before operation — df**

| Name | Age | Salary |
|---|---:|---:|
| John | 25 | 30000 |
| David | 30 | 40000 |
| Sam | 22 | 25000 |

**Syntax — Remove a column:**

```python
df = df.drop(columns=["Age"])
```

**After operation — df**

| Name | Salary |
|---|---:|
| John | 30000 |
| David | 40000 |
| Sam | 25000 |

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

**Before operation — df**

| Name | Temp |
|---|---:|
| John | 30 |
| David | 35 |

**Syntax:**

```python
df = df.rename(
    columns={"Temp": "Temperature"}
)
```

**After operation — df**

| Name | Temperature |
|---|---:|
| John | 30 |
| David | 35 |

**Operation:**
1. Finds the existing Temp column.
2. Changes its name to Temperature.
3. Returns the renamed DataFrame.

### 23. `df.astype()`

**Purpose:** Change data types.

**Before operation — df**

| Age |
|---|
| 25 |
| 30 |
| 22 |

Suppose Age is currently stored as strings.

**Syntax:**

```python
df["Age"] = df["Age"].astype(int)
```

**After operation — df**

| Age |
|---:|
| 25 |
| 30 |
| 22 |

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

**Before operation — df**

| Name | Gender |
|---|---|
| John | M |
| David | F |
| Sam | M |

**Syntax:**

```python
df["Gender"] = df["Gender"].replace({
    "M": "Male",
    "F": "Female"
})
```

**After operation — df**

| Name | Gender |
|---|---|
| John | Male |
| David | Female |
| Sam | Male |

**Operation:**
- Finds matching values.
- Replaces M with Male.
- Replaces F with Female.

### 25. `df.sort_values()`

**Purpose:** Sort rows using column values.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |

**Syntax — Ascending order:**

```python
df = df.sort_values("Age")
```

**After operation — df**

| Name | Age |
|---|---:|
| Sam | 22 |
| John | 25 |
| David | 30 |

**Syntax — Descending order:**

```python
df = df.sort_values(
    "Age",
    ascending=False
)
```

**After operation — df**

| Name | Age |
|---|---:|
| David | 30 |
| John | 25 |
| Sam | 22 |

**Operation:**
- Sorts rows according to Age.
- `ascending=True` means smallest to largest.
- `ascending=False` means largest to smallest.

### 26. `df.sort_index()`

**Purpose:** Sort rows using index labels.

**Before operation — df**

| Index | Name | Age |
|---:|---|---:|
| 2 | Sam | 22 |
| 0 | John | 25 |
| 1 | David | 30 |

**Syntax:**

```python
df = df.sort_index()
```

**After operation — df**

| Index | Name | Age |
|---:|---|---:|
| 0 | John | 25 |
| 1 | David | 30 |
| 2 | Sam | 22 |

**Operation:**
- Sorts the DataFrame using its index.
- Useful after setting a date or other index.

### 27. `df.set_index()`

**Purpose:** Make an existing column the DataFrame index.

**Before operation — df**

| Name | Date | Temperature |
|---|---|---:|
| John | 2020-01-01 | 25 |
| David | 2020-02-01 | 30 |
| Sam | 2020-03-01 | 22 |

**Syntax:**

```python
df = df.set_index("Date")
```

**After operation — df**

| Date (Index) | Name | Temperature |
|---|---|---:|
| 2020-01-01 | John | 25 |
| 2020-02-01 | David | 30 |
| 2020-03-01 | Sam | 22 |

**Operation:**
1. Takes Date from the columns.
2. Makes Date the index.
3. Date is no longer an ordinary column.
4. Useful for time-series datasets.

### 28. `df.reset_index()`

**Purpose:** Reset the existing index.

**Before operation — df**

| Date (Index) | Name | Age |
|---|---|---:|
| 2020-01-01 | John | 25 |
| 2020-02-01 | David | 30 |
| 2020-03-01 | Sam | 22 |

**Syntax:**

```python
df = df.reset_index()
```

**After operation — df**

| Index | Date | Name | Age |
|---:|---|---|---:|
| 0 | 2020-01-01 | John | 25 |
| 1 | 2020-02-01 | David | 30 |
| 2 | 2020-03-01 | Sam | 22 |

**Operation:**
- Resets the index.
- Makes the old index an ordinary column.

**If you do not want the old index as a column:**

```python
df = df.reset_index(drop=True)
```

### 29. `df.copy()`

**Purpose:** Create an independent copy of a DataFrame.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**Syntax:**

```python
df_copy = df.copy()
```

**After operation — df_copy**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**Operation:**
- Creates a separate DataFrame.
- Both DataFrames initially contain the same data.
- Changes to df_copy do not modify df through ordinary data operations.

## D. DATA ANALYSIS AND TRANSFORMATION

### 30. `df.value_counts()`

**Purpose:** Count how many times each unique value or row combination appears.

**Before operation — df**

| City |
|---|
| Chennai |
| Mumbai |
| Chennai |
| Delhi |
| Mumbai |
| Chennai |

**Syntax:**

```python
result = df["City"].value_counts()
```

**After operation — result**

| City | Count |
|---|---:|
| Chennai | 3 |
| Mumbai | 2 |
| Delhi | 1 |

**Operation:**
- Counts each unique value in a Series.
- For a DataFrame, counts unique row combinations.
- Excludes missing values by default.

### 31. `df.groupby()`

**Purpose:** Group rows based on common values.

**Before operation — df**

| City | Salary |
|---|---:|
| Chennai | 30000 |
| Mumbai | 40000 |
| Chennai | 35000 |
| Mumbai | 50000 |
| Delhi | 25000 |

**Syntax:**

```python
result = df.groupby("City")["Salary"].mean()
```

**After operation — result**

| City | Average Salary |
|---|---:|
| Chennai | 32500 |
| Delhi | 25000 |
| Mumbai | 45000 |

**Operation:**
1. Groups records by City.
2. Selects Salary.
3. Calculates average salary for each city.

**Another example — Total salary:**

```python
result = df.groupby("City")["Salary"].sum()
```

**After operation:**

| City | Total Salary |
|---|---:|
| Chennai | 65000 |
| Delhi | 25000 |
| Mumbai | 90000 |

### 32. `df.agg()`

**Purpose:** Perform one or more aggregation operations.

**Before operation — df**

| Age | Salary |
|---:|---:|
| 20 | 20000 |
| 30 | 40000 |
| 40 | 60000 |

**Syntax:**

```python
result = df.agg({
    "Age": ["mean", "min", "max"],
    "Salary": ["mean", "sum"]
})
```

**After operation — result**

| Statistic | Age | Salary |
|---|---:|---:|
| mean | 30 | 40000 |
| min | 20 | NaN |
| max | 40 | NaN |
| sum | NaN | 120000 |

**Operation:**
- Calculates multiple statistics.
- Applies different aggregations to different columns.
- Useful for dataset summaries.

### 33. `df.apply()`

**Purpose:** Apply a function to values, rows or columns.

**Before operation — df**

| Age |
|---:|
| 20 |
| 25 |
| 30 |

**Syntax:**

```python
df["Age_Doubled"] = df["Age"].apply(
    lambda x: x * 2
)
```

**After operation — df**

| Age | Age_Doubled |
|---:|---:|
| 20 | 40 |
| 25 | 50 |
| 30 | 60 |

**Operation:**
1. Takes each Age value.
2. Multiplies it by two.
3. Stores the result in a new column.

**Apply to DataFrame columns:**

```python
result = df[["Age", "Salary"]].apply(
    lambda column: column.mean()
)
```

This calculates the mean of each selected column.

### 34. `Series.map()`

**Purpose:** Transform or map individual values in a Series.

**Before operation — df**

| Name | Gender |
|---|---|
| John | M |
| David | F |
| Sam | M |

**Syntax:**

```python
df["Gender"] = df["Gender"].map({
    "M": 1,
    "F": 0
})
```

**After operation — df**

| Name | Gender |
|---|---:|
| John | 1 |
| David | 0 |
| Sam | 1 |

**Operation:**
- Maps M to 1.
- Maps F to 0.
- Unmapped values become missing values.

**Important:** `map()` is commonly used on a Series such as `df["Gender"]`, not as a standard DataFrame method.

### 35. `df.merge()`

**Purpose:** Combine two DataFrames using common columns or keys.

**Before operation — df1**

| ID | Name |
|---:|---|
| 1 | John |
| 2 | David |
| 3 | Sam |

**Before operation — df2**

| ID | Marks |
|---:|---:|
| 1 | 85 |
| 2 | 90 |
| 4 | 75 |

**Syntax:**

```python
result = df1.merge(
    df2,
    on="ID",
    how="inner"
)
```

**After operation — result**

| ID | Name | Marks |
|---:|---|---:|
| 1 | John | 85 |
| 2 | David | 90 |

**Operation:**
1. Finds matching IDs.
2. Combines corresponding records.
3. Supports inner, left, right and outer joins.

### 36. `df.join()`

**Purpose:** Combine DataFrames using their indexes by default.

**Before operation — df1**

| Index | Name |
|---:|---|
| 0 | John |
| 1 | David |
| 2 | Sam |

**Before operation — df2**

| Index | Salary |
|---:|---:|
| 0 | 30000 |
| 1 | 40000 |
| 2 | 25000 |

**Syntax:**

```python
result = df1.join(
    df2,
    how="left"
)
```

**After operation — result**

| Index | Name | Salary |
|---:|---|---:|
| 0 | John | 30000 |
| 1 | David | 40000 |
| 2 | Sam | 25000 |

**Operation:**
- Matches index labels.
- Combines corresponding columns.
- Keeps all left DataFrame rows by default.

### 37. `df.pivot_table()`

**Purpose:** Create summarized tables from data.

**Before operation — df**

| City | Gender | Salary |
|---|---|---:|
| Chennai | Male | 30000 |
| Chennai | Female | 35000 |
| Mumbai | Male | 40000 |
| Mumbai | Female | 45000 |

**Syntax:**

```python
result = df.pivot_table(
    values="Salary",
    index="City",
    columns="Gender",
    aggfunc="mean"
)
```

**After operation — result**

| City | Female | Male |
|---|---:|---:|
| Chennai | 35000 | 30000 |
| Mumbai | 45000 | 40000 |

**Operation:**
1. Groups data by City.
2. Separates the results by Gender.
3. Calculates average Salary.
4. Displays the result as a pivot table.

### 38. `df.sample()`

**Purpose:** Randomly select rows.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| Sam | 22 |
| Peter | 28 |
| Alex | 35 |

**Syntax:**

```python
sample_data = df.sample(
    n=3,
    random_state=42
)
```

**After operation — sample_data**

The DataFrame contains three randomly selected rows.

**Operation:**
- Randomly selects three rows.
- `n=3` specifies the number of rows.
- `random_state` makes the random selection reproducible.

### 39. `df.corr()`

**Purpose:** Calculate correlations between numerical columns.

**Before operation — df**

| Temperature | Sales |
|---:|---:|
| 10 | 20 |
| 20 | 40 |
| 30 | 60 |
| 40 | 80 |
| 50 | 100 |

**Syntax:**

```python
correlation = df.corr(
    numeric_only=True
)
```

**After operation — correlation**

| | Temperature | Sales |
|---|---:|---:|
| Temperature | 1.0 | 1.0 |
| Sales | 1.0 | 1.0 |

**Operation:**
- Measures linear relationships between numerical variables.
- Produces correlation values from -1 to +1.

**Interpretation:**
- +1: Perfect positive linear correlation.
- 0: No linear correlation.
- -1: Perfect negative linear correlation.

### 40. `df.nunique()`

**Purpose:** Count distinct values.

**Before operation — df**

| City |
|---|
| Chennai |
| Mumbai |
| Chennai |
| Delhi |
| Mumbai |

**Syntax:**

```python
df.nunique()
```

**After operation:**

```text
City    3
dtype: int64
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

**Before operation — df**

| Salary |
|---:|
| 20000 |
| 30000 |
| 40000 |

**Syntax:**

```python
total = df["Salary"].sum()
```

**After operation:**

```text
90000
```

**Operation:**
- Adds all available numerical values.
- Returns the total.

### 42. `df.mean()`

**Purpose:** Calculate averages.

**Before operation — df**

| Age |
|---:|
| 20 |
| 30 |
| 40 |

**Syntax:**

```python
average = df["Age"].mean()
```

**After operation:**

```text
30.0
```

**Operation:**
1. Adds available numerical values.
2. Divides by the number of valid values.
3. Returns the average.

### 43. `df.min()`

**Purpose:** Find minimum values.

**Before operation — df**

| Age |
|---:|
| 20 |
| 30 |
| 40 |

**Syntax:**

```python
minimum = df["Age"].min()
```

**After operation:**

```text
20
```

**Operation:**
- Finds the smallest Age value.

### 44. `df.max()`

**Purpose:** Find maximum values.

**Before operation — df**

| Age |
|---:|
| 20 |
| 30 |
| 40 |

**Syntax:**

```python
maximum = df["Age"].max()
```

**After operation:**

```text
40
```

**Operation:**
- Finds the largest Age value.

## E. SAVING DATA

### 45. `df.to_csv()`

**Purpose:** Save a DataFrame as a CSV file.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**Syntax:**

```python
df.to_csv(
    "processed_data.csv",
    index=False
)
```

**After operation:**

A new file named `processed_data.csv` is created containing the DataFrame data.

**Operation:**
- Exports DataFrame data into a CSV file.
- `index=False` prevents exporting the index as an extra column.

### 46. `df.to_excel()`

**Purpose:** Save a DataFrame as an Excel file.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**Syntax:**

```python
df.to_excel(
    "processed_data.xlsx",
    index=False
)
```

**After operation:**

A new file named `processed_data.xlsx` is created containing the DataFrame data.

**Operation:**
- Exports data into an Excel spreadsheet.
- `index=False` prevents exporting the index.

### 47. `df.to_parquet()`

**Purpose:** Save a DataFrame as a Parquet file.

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |

**Syntax:**

```python
df.to_parquet(
    "processed_data.parquet",
    index=False
)
```

**After operation:**

A new file named `processed_data.parquet` is created containing the DataFrame data.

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
- Does not assign the result back to `df`.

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

**Before operation — training data**

| Age |
|---:|
| 20 |
| NaN |
| 30 |

**Syntax:**

```python
median_age = X_train["Age"].median()

X_train["Age"] = X_train["Age"].fillna(median_age)
X_test["Age"] = X_test["Age"].fillna(median_age)
```

**After operation:**

Missing values are replaced using the median calculated from training data.

**Operation:**
- Calculates the median using training data only.
- Reuses the same median for test data.
- Prevents test-data leakage.

## 3. Preserve chronological order in time-series datasets

**Before operation — df**

| Date | Temperature |
|---|---:|
| 2020-03-01 | 30 |
| 2020-01-01 | 20 |
| 2020-02-01 | 25 |

**Syntax:**

```python
df = df.set_index("Date").sort_index()
```

**After operation — df**

| Date (Index) | Temperature |
|---|---:|
| 2020-01-01 | 20 |
| 2020-02-01 | 25 |
| 2020-03-01 | 30 |

**Operation:**
- Makes Date the index.
- Sorts observations chronologically.
- Useful for time-series datasets.

When splitting time-series data, avoid randomly shuffling observations.

## 4. Check duplicate records

**Before operation — df**

| Name | Age |
|---|---:|
| John | 25 |
| David | 30 |
| John | 25 |

**Syntax:**

```python
df.duplicated().sum()
```

**After operation:**

```text
1
```

**Operation:**
- Identifies duplicate rows.
- Counts duplicate occurrences.

Do not automatically delete duplicate timestamps without checking whether multiple observations at the same time are legitimate.

## 5. Separate input features and target

**Before operation — df**

| Temperature | Humidity | Rainfall | Target |
|---:|---:|---:|---:|
| 25 | 60 | 10 | 30 |
| 28 | 65 | 15 | 35 |
| 30 | 70 | 20 | 40 |

**Syntax:**

```python
features = ["Temperature", "Humidity", "Rainfall"]

X = df[features].copy()

y = df["Target"].copy()
```

**After operation — X**

| Temperature | Humidity | Rainfall |
|---:|---:|---:|
| 25 | 60 | 10 |
| 28 | 65 | 15 |
| 30 | 70 | 20 |

**After operation — y**

| Target |
|---:|
| 30 |
| 35 |
| 40 |

**Operation:**
- `X` contains input features.
- `y` contains the target variable.
- `.copy()` creates separate DataFrame or Series objects.

## 6. Save processed datasets

**Syntax:**

```python
df.to_parquet(
    "processed_data.parquet",
    index=False
)
```

**Operation:**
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
