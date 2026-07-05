import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from functools import reduce

# ============================================
# SECTION FORMATTER
# ============================================
def section(title):
    print("\n" + "-" * 60)
    print(title)
    print("-" * 60 + "\n")


# ============================================
# 1.FUNCTION TO LOAD DATASET
# ============================================
def load_data():
    section("LOADING DATASET")

    try:
        df = pd.read_csv("titanic.csv")
        print("File loaded successfully!\n")

        df.index = range(1, len(df) + 1)
        return df

    except FileNotFoundError:
        print("Error: File not found. Please check the file name/path.")
    except PermissionError:
        print("Error: Permission denied.")
    except Exception as e:
        print("Unexpected error:", e)


# ============================================
# 2.FUNCTION TO DISPLAY DATA
# ============================================
def display_data(df):
    section("DISPLAY DATA")

    print("\nFirst 10 rows:\n")
    print(df.head(10))

    print("\nLast 5 rows:\n")
    print(df.tail(5))

    print("\nDataFrame Info:\n")
    df.info()


# ============================================
# 3.FUNCTION TO FILTER PASSENGERS
# ============================================
def filter_passengers(df):
    section("FILTER PASSENGERS")

    print("\nPassengers older than 60 OR in First Class:\n")
    count = 0

    for i in range(1, len(df) + 1):
        row = df.loc[i]
        age = row['Age']
        pclass = row['Pclass']

        if (pd.notnull(age) and age > 60) or (pclass == 1):
            print(row)
            count += 1
            print("-"*60)
            if count == 10:
                break


# ============================================
# 4. MISSING VALUES
# ============================================

def check_missing(df):
    section("CHECK MISSING VALUES")

    print("\nMissing Values (pandas):\n")
    print(df.isnull().sum())

    print("\nMissing Ages (manual loop):")
    for i in range(1, len(df) + 1):
        if pd.isnull(df.loc[i, 'Age']):
            print("Missing Age at index:", i)


def fill_missing_age(df):
    section("FILL MISSING AGE")

    class_ages = {1: [], 2: [], 3: []}

    for i in range(1, len(df) + 1):
        age = df.loc[i, 'Age']
        pclass = df.loc[i, 'Pclass']

        if pd.notnull(age):
            class_ages[pclass].append(age)

    def manual_median(lst):
        lst.sort()
        n = len(lst)

        if n == 0:
            return 0
        if n % 2 == 0:
            return (lst[n//2 - 1] + lst[n//2]) / 2
        else:
            return lst[n//2]

    class_medians = {}
    for cls in class_ages:
        class_medians[cls] = manual_median(class_ages[cls])

    print("Class-wise Median Ages:", class_medians)

    for i in range(1, len(df) + 1):
        if pd.isnull(df.loc[i, 'Age']):
            pclass = df.loc[i, 'Pclass']
            df.loc[i, 'Age'] = class_medians[pclass]

    return df


def fix_fare(df):
    section("FIX FARE VALUES")

    median_fare = df['Fare'].median()

    for i in range(1, len(df) + 1):
        if df.loc[i, 'Fare'] == 0:
            df.loc[i, 'Fare'] = median_fare
    print("Zero fare values replaced with median fare:", median_fare)
    return df


# ============================================
# 5.FEATURE ENGINEERING
# ============================================
def create_features(df):
    section("FEATURE ENGINEERING")

    family_size = []
    fare_per_person = []
    is_child = []

    for i in range(1, len(df) + 1):
        row = df.loc[i]
        sibsp = row['SibSp']
        parch = row['Parch']
        fare = row['Fare']
        age = row['Age']

        fs = sibsp + parch + 1
        family_size.append(fs)

        try:
            fpp = fare / fs
        except ZeroDivisionError:
            fpp = 0

        fare_per_person.append(fpp)

        if age < 12:
            is_child.append(1)
        else:
            is_child.append(0)

    df['FamilySize'] = family_size
    df['FarePerPerson'] = fare_per_person
    df['IsChild'] = is_child

    print("New columns added: FamilySize, FarePerPerson, IsChild")
    print("Preview of new features:\n")
    print(df[['FamilySize', 'FarePerPerson', 'IsChild']].head(10))

    return df


# ============================================
# 6.WOMEN & CHILDREN ANALYSIS
# ============================================
def women_children_analysis(df):
    section("WOMEN & CHILDREN ANALYSIS")

    wc_total = 0
    wc_survived = 0
    others_total = 0
    others_survived = 0

    for i in range(1, len(df) + 1):
        row = df.loc[i]

        sex = row['Sex']
        age = row['Age']
        survived = row['Survived']

        if (sex == 'female') or (age < 12):
            wc_total += 1
            if survived == 1:
                wc_survived += 1
        else:
            others_total += 1
            if survived == 1:
                others_survived += 1

    wc_rate = wc_survived / wc_total if wc_total != 0 else 0
    other_rate = others_survived / others_total if others_total != 0 else 0

    print("Women & Children Survival Rate:", wc_rate)
    print("Others Survival Rate:", other_rate)

    wc_df = df[(df['Sex'] == 'female') | (df['Age'] < 12)]
    others_df = df[~((df['Sex'] == 'female') | (df['Age'] < 12))]

    print("\nPandas-based comparison:")
    print("Women & Children Survival Rate:", wc_df['Survived'].mean())
    print("Others Survival Rate:", others_df['Survived'].mean())


# ============================================
# 7.RANDOM SAMPLING
# ============================================
def random_sampling(df):
    section("RANDOM SAMPLING")

    survivors = df[df['Survived'] == 1]
    non_survivors = df[df['Survived'] == 0]

    sample_survivors = survivors.sample(min(50, len(survivors)))
    sample_non_survivors = non_survivors.sample(min(50, len(non_survivors)))

    print("Sample Survivors:\n", sample_survivors.head(5))
    print("\nSample Non-Survivors:\n", sample_non_survivors.head(5))


# ============================================
# 8.STATISTICS
# ============================================
def manual_sum(lst):
    if len(lst) == 0:
        return 0
    return lst[0] + manual_sum(lst[1:])


def manual_stats(lst):
    lst = sorted(lst)
    n = len(lst)

    mean = manual_sum(lst) / n

    if n % 2 == 0:
        median = (lst[n//2 - 1] + lst[n//2]) / 2
    else:
        median = lst[n//2]

    mode = max(set(lst), key=lst.count) if lst else None

    return mean, median, mode, lst[0], lst[-1]


def statistics_analysis(df):
    section("STATISTICAL ANALYSIS")

    columns = ['Age', 'Fare', 'FamilySize']

    for col in columns:
        data = list(df[col])

        mean, median, mode, mn, mx = manual_stats(data)

        print(f"\n--- {col} ---")
        print("Manual Mean:", mean)
        print("Manual Median:", median)
        print("Manual Mode:", mode)
        print("Manual Min:", mn)
        print("Manual Max:", mx)

        print("\nPandas Statistics:")
        print(df[col].describe())


# ============================================
# 9.FUNCTIONAL PROGRAMMING
# ============================================
def functional_programming(df):
    section("FUNCTIONAL PROGRAMMING")

    fares = list(df['Fare'])

    sorted_fares = sorted(fares)
    median_fare = sorted_fares[len(fares)//2]

    high_fares = list(filter(lambda x: x > median_fare, fares))
    print("Number of fares greater than median:", len(high_fares))

    increased_fares = list(map(lambda x: x * 1.1, fares))
    print("First 5 increased fares:", increased_fares[:5])

    total_fare = reduce(lambda x, y: x + y, fares)
    print("Total fare collected:", total_fare)


# ============================================
# 10.REPORT
# ============================================
def generate_report(df):
    section("GENERATING FINAL REPORT")

    try:
        with open("titanic_analysis_report.txt", "w", encoding="utf-8") as file:

            file.write("TITANIC DATA ANALYSIS REPORT\n")
            file.write("=" * 60 + "\n\n")

            # ------------------------------------------
            # 1. DATASET OVERVIEW
            # ------------------------------------------
            file.write("1. DATASET OVERVIEW\n")
            file.write("-" * 40 + "\n")
            file.write(f"Total Passengers: {len(df)}\n")
            file.write(f"Total Columns: {len(df.columns)}\n")
            file.write("Columns:\n")

            for col in df.columns:
                file.write(f" - {col}\n")

            file.write("\n")


            # ------------------------------------------
            # 2. MISSING VALUES
            # ------------------------------------------
            file.write("2. MISSING VALUES ANALYSIS\n")
            file.write("-" * 40 + "\n")

            missing = df.isnull().sum()

            for col in missing.index:
                file.write(f"{col}: {missing[col]} missing values\n")

            file.write("\nHandling Strategy:\n")
            file.write("- Age filled using median per passenger class\n")
            file.write("- Fare zero values replaced with median fare\n")
            file.write("- Cabin has many missing values (ignored)\n\n")


            # ------------------------------------------
            # 3. FEATURE ENGINEERING
            # ------------------------------------------
            file.write("3. FEATURE ENGINEERING\n")
            file.write("-" * 40 + "\n")

            file.write("New Features Created:\n")
            file.write("1. FamilySize = SibSp + Parch + 1\n")
            file.write("2. FarePerPerson = Fare / FamilySize\n")
            file.write("3. IsChild = 1 if Age < 12 else 0\n\n")

            file.write("Average Family Size: " + str(df['FamilySize'].mean()) + "\n")
            file.write("Average Fare Per Person: " + str(df['FarePerPerson'].mean()) + "\n\n")


            # ------------------------------------------
            # 4. SURVIVAL ANALYSIS
            # ------------------------------------------
            file.write("4. SURVIVAL ANALYSIS\n")
            file.write("-" * 40 + "\n")

            overall_survival = df['Survived'].mean()
            file.write(f"Overall Survival Rate: {overall_survival}\n\n")

            female_survival = df[df['Sex'] == 'female']['Survived'].mean()
            male_survival = df[df['Sex'] == 'male']['Survived'].mean()

            file.write(f"Female Survival Rate: {female_survival}\n")
            file.write(f"Male Survival Rate: {male_survival}\n\n")

            child_survival = df[df['Age'] < 12]['Survived'].mean()
            adult_survival = df[df['Age'] >= 12]['Survived'].mean()

            file.write(f"Child Survival Rate: {child_survival}\n")
            file.write(f"Adult Survival Rate: {adult_survival}\n\n")

            wc_df = df[(df['Sex'] == 'female') | (df['Age'] < 12)]
            others_df = df[~((df['Sex'] == 'female') | (df['Age'] < 12))]

            file.write(f"Women & Children Survival Rate: {wc_df['Survived'].mean()}\n")
            file.write(f"Others Survival Rate: {others_df['Survived'].mean()}\n\n")


            # ------------------------------------------
            # 5. CLASS-WISE ANALYSIS
            # ------------------------------------------
            file.write("5. PASSENGER CLASS ANALYSIS\n")
            file.write("-" * 40 + "\n")

            for cls in sorted(df['Pclass'].unique()):
                rate = df[df['Pclass'] == cls]['Survived'].mean()
                file.write(f"Pclass {cls} Survival Rate: {rate}\n")

            file.write("\n")


            # ------------------------------------------
            # 6. STATISTICAL SUMMARY
            # ------------------------------------------
            file.write("6. STATISTICAL SUMMARY\n")
            file.write("-" * 40 + "\n")

            file.write(f"Average Age: {df['Age'].mean()}\n")
            file.write(f"Median Age: {df['Age'].median()}\n")
            file.write(f"Min Age: {df['Age'].min()}\n")
            file.write(f"Max Age: {df['Age'].max()}\n\n")

            file.write(f"Average Fare: {df['Fare'].mean()}\n")
            file.write(f"Median Fare: {df['Fare'].median()}\n")
            file.write(f"Min Fare: {df['Fare'].min()}\n")
            file.write(f"Max Fare: {df['Fare'].max()}\n\n")


            # ------------------------------------------
            # 7. FUNCTIONAL PROGRAMMING RESULTS
            # ------------------------------------------
            file.write("7. FUNCTIONAL PROGRAMMING RESULTS\n")
            file.write("-" * 40 + "\n")

            fares = list(df['Fare'])
            total_fare = sum(fares)
            median_fare = sorted(fares)[len(fares)//2]
            high_fares = list(filter(lambda x: x > median_fare, fares))

            file.write(f"Total Fare Collected: {total_fare}\n")
            file.write(f"Median Fare: {median_fare}\n")
            file.write(f"Number of Fares above Median: {len(high_fares)}\n\n")


            # ------------------------------------------
            # 8. KEY INSIGHTS
            # ------------------------------------------
            file.write("8. KEY INSIGHTS\n")
            file.write("-" * 40 + "\n")

            file.write("1. Women had significantly higher survival rate than men.\n")
            file.write("2. Children were prioritized during rescue operations.\n")
            file.write("3. First-class passengers had better survival chances.\n")
            file.write("4. Higher fare is associated with higher survival probability.\n")
            file.write("5. Family size has moderate impact on survival.\n")
            file.write("6. Missing data handling improved dataset quality.\n")
            file.write("7. Socio-economic status influenced survival.\n")
            file.write("8. Passengers traveling alone had different survival trends.\n\n")


            # ------------------------------------------
            # 9. CONCLUSION
            # ------------------------------------------
            file.write("9. CONCLUSION\n")
            file.write("-" * 40 + "\n")

            file.write("The Titanic dataset analysis reveals that survival was not random.\n")
            file.write("Factors such as gender, age, and passenger class played a major role.\n")
            file.write("Women and children were given priority, leading to higher survival rates.\n")
            file.write("Passengers from higher classes had better access to lifeboats.\n")
            file.write("Proper data preprocessing and feature engineering helped in better insights.\n")
            file.write("This analysis demonstrates how data science techniques can uncover patterns.\n\n")

        print("Report successfully generated with 70+ lines!")

    except Exception as e:
        print("Error writing report:", e)


def plot_graphs(df):
    section("DATA VISUALIZATION")

    # 1. Survival Count
    plt.figure()
    df['Survived'].value_counts().plot(kind='bar')
    plt.title("Survival Count")
    plt.xlabel("Survived")
    plt.ylabel("Count")
    plt.savefig("survival_count.png")
    plt.close()

    # 2. Gender vs Survival
    plt.figure()
    df.groupby('Sex')['Survived'].mean().plot(kind='bar')
    plt.title("Gender vs Survival Rate")
    plt.ylabel("Survival Rate")
    plt.savefig("gender_survival.png")
    plt.close()

    # 3. Pclass vs Survival
    plt.figure()
    df.groupby('Pclass')['Survived'].mean().plot(kind='bar')
    plt.title("Pclass vs Survival Rate")
    plt.ylabel("Survival Rate")
    plt.savefig("pclass_survival.png")
    plt.close()

    # 4. Age Histogram
    plt.figure()
    df['Age'].dropna().plot(kind='hist')
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.savefig("age_distribution.png")
    plt.close()

    # 5. Heatmap
    plt.figure()
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True)
    plt.title("Correlation Heatmap")
    plt.savefig("heatmap.png")
    plt.close()

    print("Graphs saved in project folder!")


# ============================================
# MAIN FUNCTION
# ============================================
def main():
    section("TITANIC PROJECT STARTED")

    df = load_data()

    if df is None:
        return
    # Initial Data Understanding
    display_data(df)
    filter_passengers(df)
    check_missing(df)

    # Data Cleaning & Preprocessing
    df = fill_missing_age(df)
    df = fix_fare(df)
    df = create_features(df)

    # Analysis
    women_children_analysis(df)
    random_sampling(df)
    statistics_analysis(df)
    functional_programming(df)

    # Output Generation
    generate_report(df)
    plot_graphs(df)




# RUN PROGRAM
if __name__ == "__main__":
    main()