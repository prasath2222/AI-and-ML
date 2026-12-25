# Pandas (pd) and DataFrame (df) — AI/ML Engineering Notes

# PART 1: PANDAS FUNCTIONS (pd.)

These functions are provided by the Pandas library.

## 1. pd.read_csv()

Purpose: Read a CSV file and load its data into a DataFrame.

Syntax:
df = pd.read_csv("data.csv")

Operation:
- Opens the CSV file.
- Reads its rows and columns.
- Creates a DataFrame.
- Stores the DataFrame in df.

## 2. pd.read_excel()

Purpose: Read an Excel file.

Syntax:
df = pd.read_excel("data.xlsx")

Operation:
- Opens the Excel file.
- Reads spreadsheet data.
- Creates a DataFrame.

## 3. pd.to_datetime()

Purpose: Convert values into date/time format.

Syntax:
df["Date"] = pd.to_datetime(df["Date"])

Operation:
- Takes existing date values.
- Converts them into datetime values.
- Stores the converted values in the Date column.

## 4. pd.to_numeric()

Purpose: Convert values into numerical format.

Syntax:
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

Operation:
- Converts values into numbers.
- Invalid values become NaN when errors="coerce".

## 5. pd.date_range()

Purpose: Generate a sequence of dates.

Syntax:
dates = pd.date_range(start="2020-01-01", end="2020-12-01", freq="MS")

Operation:
- Starts from January 2020.
- Generates dates at monthly intervals.
- MS means Month Start.

## 6. pd.concat()

Purpose: Combine DataFrames vertically or horizontally.

Syntax:
result = pd.concat([df1, df2], axis=0)

Operation:
- Combines df1 and df2.
- axis=0 combines rows.
- axis=1 combines columns.

## 7. pd.merge()

Purpose: Combine DataFrames using a common column.

Syntax:
result = pd.merge(df1, df2, on="ID", how="inner")

Operation:
- Finds matching ID values.
- Combines corresponding rows.
- inner keeps only matching IDs.

## 8. pd.isna()

Purpose: Identify missing values.

Syntax:
df_missing = pd.isna(df)

Operation:
- Checks every value.
- Returns True for missing values.
- Returns False for available values.

## 9. pd.notna()

Purpose: Identify non-missing values.

Syntax:
df_valid = pd.notna(df)

Operation:
- Returns True for available values.
- Returns False for missing values.

## 10. pd.get_dummies()

Purpose: Convert categorical data into dummy/one-hot encoded columns.

Syntax:
encoded = pd.get_dummies(df, columns=["City"], dtype=int)

Operation:
- Identifies unique categories.
- Creates separate columns for categories.
- Represents category membership using 0 and 1.

## 11. pd.cut()

Purpose: Divide numerical values into predefined ranges.

Syntax:
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 18, 35, 60, 100],
    labels=["Child", "Young", "Adult", "Senior"]
)

Operation:
- Divides Age into ranges.
- Assigns each value to a category.
- Stores the category in Age_Group.

## 12. pd.crosstab()

Purpose: Create a frequency table between categorical variables.

Syntax:
result = pd.crosstab(df["Gender"], df["City"])

Operation:
- Compares Gender and City.
- Counts how many records belong to each combination.

# PART 2: USEFUL PANDAS FUNCTIONS (pd.)

## 13. pd.qcut()

Purpose: Divide numerical data into quantile-based groups.

Syntax:
df["Group"] = pd.qcut(df["Salary"], q=4)

Operation:
- Divides values into four groups.
- Each group contains approximately the same number of observations.

## 14. pd.to_timedelta()

Purpose: Convert values into time durations.

Syntax:
df["Duration"] = pd.to_timedelta(df["Duration"])

Operation:
- Converts duration values into Pandas timedelta format.
- Useful for time differences and durations.

## 15. pd.read_parquet()

Purpose: Read a Parquet file.

Syntax:
df = pd.read_parquet("data.parquet")

Operation:
- Reads structured columnar data.
- Loads it into a DataFrame.
- Common in large-scale ML datasets.

## 16. pd.DataFrame()

Purpose: Create a DataFrame manually.

Syntax:
df = pd.DataFrame({
    "Name": ["John", "David"],
    "Age": [25, 30]
})

Operation:
- Creates columns from dictionary keys.
- Creates rows from the corresponding values.

## 17. pd.Series()

Purpose: Create a one-dimensional labelled data structure.

Syntax:
ages = pd.Series([25, 30, 22])

Operation:
- Stores a sequence of values.
- Assigns an index to each value.
- Represents one-dimensional data.

# PART 3: DATAFRAME METHODS AND ATTRIBUTES (df.)

These methods and attributes operate on an existing DataFrame.

# A. INSPECTING DATA

## 1. df.head()

Purpose: Display the first five rows by default.

Syntax:
df.head()

Operation:
- Displays the first five records.
- Useful for checking dataset structure.

## 2. df.tail()

Purpose: Display the last five rows by default.

Syntax:
df.tail()

Operation:
- Displays the last five records.
- Useful for checking the end of a dataset.

## 3. df.info()

Purpose: Display dataset information.

Syntax:
df.info()

Operation:
- Shows column names.
- Shows non-null counts.
- Shows data types.
- Shows memory usage.

## 4. df.describe()

Purpose: Generate statistical summaries.

Syntax:
df.describe()

Operation:
- Calculates count.
- Calculates mean.
- Calculates standard deviation.
- Shows minimum and maximum.
- Shows quartiles.

## 5. df.shape

Purpose: Get the dimensions of a DataFrame.

Syntax:
df.shape

Operation:
- Returns (rows, columns).
- Example: (252, 7).

## 6. df.columns

Purpose: Get all column names.

Syntax:
df.columns

Operation:
- Returns the names of all columns.

## 7. df.dtypes

Purpose: Check data types of columns.

Syntax:
df.dtypes

Operation:
- Displays each column's data type.
- Examples: int64, float64, object, datetime64.

## 8. df.index

Purpose: Get information about the DataFrame index.

Syntax:
df.index

Operation:
- Displays index labels.
- Shows index type and range.

# B. SELECTING AND FILTERING DATA

## 9. df["Age"]

Purpose: Select one column.

Syntax:
ages = df["Age"]

Operation:
- Returns one Series.
- Contains the Age values.

## 10. df[["Age", "Salary"]]

Purpose: Select multiple columns.

Syntax:
selected = df[["Age", "Salary"]]

Operation:
- Returns a DataFrame.
- Contains the selected columns.

## 11. df.loc[]

Purpose: Select rows and columns using labels.

Syntax:
selected = df.loc[0:4, ["Age", "Salary"]]

Operation:
- Selects rows using index labels.
- Selects specified columns.
- Label-based selection.

## 12. df.iloc[]

Purpose: Select rows and columns using integer positions.

Syntax:
selected = df.iloc[0:5, 0:2]

Operation:
- Selects rows by position.
- Selects columns by position.
- Position-based selection.
- Stop position is excluded.

## 13. df.query()

Purpose: Filter rows using conditions.

Syntax:
result = df.query("Age > 25")

Operation:
- Checks the Age condition.
- Returns rows where Age is greater than 25.

## 14. df.isin()

Purpose: Check whether values belong to a specified list.

Syntax:
result = df[df["City"].isin(["Chennai", "Mumbai"])]

Operation:
- Checks each City value.
- Keeps rows matching Chennai or Mumbai.

# C. CLEANING AND MODIFYING DATA

## 15. df.isnull()

Purpose: Identify missing values.

Syntax:
df.isnull()

Operation:
- Checks every cell.
- Returns True for missing values.

## 16. df.notnull()

Purpose: Identify non-missing values.

Syntax:
df.notnull()

Operation:
- Checks every cell.
- Returns True for available values.

## 17. df.dropna()

Purpose: Remove rows or columns containing missing values.

Syntax:
df = df.dropna()

Operation:
- Removes rows containing missing values by default.
- axis=1 removes columns containing missing values.

## 18. df.fillna()

Purpose: Fill missing values.

Syntax:
df["Age"] = df["Age"].fillna(df["Age"].median())

Operation:
- Finds missing Age values.
- Replaces them with the median Age.

## 19. df.duplicated()

Purpose: Identify duplicate rows.

Syntax:
df.duplicated()

Operation:
- Checks whether rows are duplicated.
- Returns True for duplicate occurrences.

## 20. df.drop_duplicates()

Purpose: Remove duplicate rows.

Syntax:
df = df.drop_duplicates()

Operation:
- Removes duplicate rows.
- Keeps the first occurrence by default.

## 21. df.drop()

Purpose: Remove rows or columns.

Syntax:
df = df.drop(columns=["Age"])

Operation:
- Removes the Age column.
- Returns a modified DataFrame.

## 22. df.rename()

Purpose: Rename columns or index labels.

Syntax:
df = df.rename(columns={"Temp": "Temperature"})

Operation:
- Finds the existing Temp column.
- Changes its name to Temperature.

## 23. df.astype()

Purpose: Change data types.

Syntax:
df["Age"] = df["Age"].astype(int)

Operation:
- Converts Age values into integers.
- Fails if values cannot be converted.

## 24. df.replace()

Purpose: Replace specific values.

Syntax:
df["Gender"] = df["Gender"].replace({"M": "Male", "F": "Female"})

Operation:
- Finds matching values.
- Replaces M with Male.
- Replaces F with Female.

## 25. df.sort_values()

Purpose: Sort rows using column values.

Syntax:
df = df.sort_values("Age")

Operation:
- Sorts rows by Age.
- Default order is ascending.

## 26. df.sort_index()

Purpose: Sort rows using index labels.

Syntax:
df = df.sort_index()

Operation:
- Sorts the DataFrame using its index.

## 27. df.set_index()

Purpose: Make an existing column the DataFrame index.

Syntax:
df = df.set_index("Date")

Operation:
- Takes Date from the columns.
- Makes Date the index.
- Useful for time-series datasets.

## 28. df.reset_index()

Purpose: Reset the existing index.

Syntax:
df = df.reset_index(drop=True)

Operation:
- Replaces the current index with a default integer index.
- drop=True prevents the old index from becoming a column.

## 29. df.copy()

Purpose: Create an independent copy of a DataFrame.

Syntax:
df_copy = df.copy()

Operation:
- Creates a separate DataFrame.
- Changes to df_copy do not modify df in ordinary data operations.

# D. DATA ANALYSIS AND TRANSFORMATION

## 30. df.value_counts()

Purpose: Count how many times each unique value or row combination appears.

Syntax:
df["City"].value_counts()

Operation:
- Counts each unique City.
- Displays frequency counts.
- For a DataFrame, can count unique row combinations.

## 31. df.groupby()

Purpose: Group rows based on common values.

Syntax:
result = df.groupby("City")["Salary"].mean()

Operation:
- Groups records by City.
- Selects Salary.
- Calculates average salary for each city.

## 32. df.agg()

Purpose: Perform one or more aggregation operations.

Syntax:
result = df.agg({
    "Age": ["mean", "min", "max"],
    "Salary": ["mean", "sum"]
})

Operation:
- Calculates multiple statistics.
- Can apply different aggregations to different columns.

## 33. df.apply()

Purpose: Apply a function along rows or columns.

Syntax:
df["Age_Doubled"] = df["Age"].apply(lambda x: x * 2)

Operation:
- Takes each Age value.
- Multiplies it by two.
- Stores the result in a new column.

## 34. df.map()

Purpose: Transform individual values in a Series.

Syntax:
df["Gender"] = df["Gender"].map({
    "M": 1,
    "F": 0
})

Operation:
- Maps M to 1.
- Maps F to 0.
- Unmapped values become missing values.

## 35. df.merge()

Purpose: Combine two DataFrames using common columns.

Syntax:
result = df1.merge(df2, on="ID", how="inner")

Operation:
- Finds matching IDs.
- Combines corresponding records.
- Supports inner, left, right and outer joins.

## 36. df.join()

Purpose: Combine DataFrames using their indexes by default.

Syntax:
result = df1.join(df2, how="left")

Operation:
- Matches index labels.
- Combines corresponding columns.
- Keeps all left DataFrame rows by default.

## 37. df.pivot_table()

Purpose: Create summarized tables from data.

Syntax:
result = df.pivot_table(
    values="Salary",
    index="City",
    aggfunc="mean"
)

Operation:
- Groups Salary by City.
- Calculates the average.
- Displays the result as a pivot table.

## 38. df.sample()

Purpose: Randomly select rows.

Syntax:
sample_data = df.sample(n=10, random_state=42)

Operation:
- Randomly selects 10 rows.
- random_state makes the selection reproducible.

## 39. df.corr()

Purpose: Calculate correlations between numerical columns.

Syntax:
correlation = df.corr(numeric_only=True)

Operation:
- Measures relationships between numerical variables.
- Produces correlation values from -1 to +1.

## 40. df.nunique()

Purpose: Count distinct values.

Syntax:
df.nunique()

Operation:
- Counts unique values in each column.
- Excludes missing values by default.

## 41. df.sum()

Purpose: Calculate sums.

Syntax:
df["Salary"].sum()

Operation:
- Adds all values in Salary.
- Returns the total.

## 42. df.mean()

Purpose: Calculate averages.

Syntax:
df["Age"].mean()

Operation:
- Adds available numerical values.
- Divides by the number of valid values.
- Returns the average.

## 43. df.min()

Purpose: Find minimum values.

Syntax:
df["Age"].min()

Operation:
- Finds the smallest Age value.

## 44. df.max()

Purpose: Find maximum values.

Syntax:
df["Age"].max()

Operation:
- Finds the largest Age value.

# E. SAVING DATA

## 45. df.to_csv()

Purpose: Save a DataFrame as a CSV file.

Syntax:
df.to_csv("processed_data.csv", index=False)

Operation:
- Exports DataFrame data.
- index=False prevents exporting the index as an extra column.

## 46. df.to_excel()

Purpose: Save a DataFrame as an Excel file.

Syntax:
df.to_excel("processed_data.xlsx", index=False)

Operation:
- Exports data into an Excel spreadsheet.
- index=False prevents exporting the index.

## 47. df.to_parquet()

Purpose: Save a DataFrame as a Parquet file.

Syntax:
df.to_parquet("processed_data.parquet", index=False)

Operation:
- Saves data in columnar Parquet format.
- Useful for efficient storage and data processing.

# PART 4: IMPORTANT SYNTAX DISTINCTIONS

## 1. pd.function() versus df.method()

pd.to_datetime(df["Date"])

- pd.to_datetime() is a Pandas library function.
- df["Date"] supplies the actual column values.

df.sort_values("Date")

- sort_values() is a DataFrame method.
- "Date" tells it which column to sort by.

## 2. Single brackets versus double brackets

df["Age"]

- Returns one Series.

df[["Age"]]

- Returns one-column DataFrame.

df[["Age", "Salary"]]

- Returns a DataFrame containing two columns.

## 3. Assignment versus returning a result

df = df.drop(columns=["Age"])

- Stores the returned DataFrame back into df.

df.drop(columns=["Age"])

- Returns a DataFrame without Age.
- Does not assign the result back to df.

## 4. Method versus attribute

df.head()

- Method.
- Uses parentheses.

df.shape

- Attribute.
- Does not use parentheses.

df.columns

- Attribute.
- Does not use parentheses.

# PART 5: IMPORTANT AI/ML REMINDERS

1. Never fit a preprocessing scaler on the complete dataset before splitting into training and test data. Fit on training data and transform test data.

2. Avoid data leakage when handling missing values, encoding categories and feature selection.

3. For time-series datasets, preserve chronological order when splitting training and testing data.

4. Do not blindly remove duplicate records. Check whether they represent genuinely duplicated observations.

5. Keep the original dataset when necessary:
   X = df[features].copy()
   y = df["Target"].copy()

6. Use the appropriate storage format for your dataset. Parquet is useful for larger structured datasets.

7. You do not need to memorise every parameter. Understand each operation, its purpose, and when to use it.
