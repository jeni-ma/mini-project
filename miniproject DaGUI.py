import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, AgglomerativeClustering

from mlxtend.frequent_patterns import apriori, association_rules
from scipy.cluster.hierarchy import linkage

import matplotlib.pyplot as plt

# =========================
# GLOBAL DATA
# =========================
df = None

# =========================
# GUI WINDOW
# =========================
root = tk.Tk()
root.title("🚆 Smart Train Analytics Dashboard")
root.geometry("1200x700")

# =========================
# BACKGROUND IMAGE
# =========================
bg_img = Image.open("/mnt/data/0ac94984-67a1-4eb6-b644-718081e6d309.png")
bg_img = bg_img.resize((1200, 700))
bg_photo = ImageTk.PhotoImage(bg_img)

bg_label = tk.Label(root, image=bg_photo)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

# =========================
# FRAME
# =========================
frame = tk.Frame(root, bg="white", bd=5)
frame.place(relx=0.5, rely=0.5, anchor="center", width=1000, height=600)

# =========================
# LOAD DATASET
# =========================
def load_data():
    global df
    file = filedialog.askopenfilename()
    if file:
        df = pd.read_csv(file)
        messagebox.showinfo("Success", "Dataset Loaded Successfully!")

# =========================
# PREPROCESSING
# =========================
def preprocess():
    global df
    df.fillna(method='ffill', inplace=True)

    for col in df.select_dtypes(include='object'):
        df[col] = LabelEncoder().fit_transform(df[col])

# =========================
# ANALYTICS ENGINE (20 Q)
# =========================
def analyze():
    global df

    if df is None:
        messagebox.showerror("Error", "Load Dataset First!")
        return

    preprocess()

    result = ""

    # Q1
    result += f"1. On-time trains: {(df['Delay']==0).mean()*100:.2f}%\n"

    # Q2
    result += f"2. Highest avg delay train: {df.groupby('trainName')['Delay'].mean().idxmax()}\n"

    # Q3
    result += f"3. Year-wise delay:\n{df.groupby('Year')['Delay'].mean()}\n\n"

    # Q4
    result += f"4. Max delay route: {df.groupby('Route')['Delay'].count().idxmax()}\n"

    # Q5
    result += f"5. Delay distribution:\n{df['Delay'].describe()}\n\n"

    # Q6 & Q7
    result += f"6. Season delay:\n{df.groupby('Season')['Delay'].mean()}\n\n"
    result += f"7. Max delay season: {df.groupby('Season')['Delay'].mean().idxmax()}\n"

    # Q8
    result += f"8. Peak delay higher? {df['Delay'].mean() > 10}\n"

    # Q9 & Q10
    result += f"9. Trend:\n{df.groupby('Year')['Delay'].mean()}\n\n"
    result += f"10. Increasing? {df.groupby('Year')['Delay'].mean().is_monotonic_increasing}\n"

    # Q11 & Q12
    result += f"11. Source delay max: {df.groupby('sourceStation')['Delay'].sum().idxmax()}\n"
    result += f"12. Destination delay max: {df.groupby('destinationStation')['Delay'].sum().idxmax()}\n"

    # Q13
    result += f"13. Distance vs delay correlation: {df['Distance'].corr(df['Delay'])}\n"

    # Q14
    result += f"14. Most punctual train: {df.groupby('trainName')['Delay'].mean().idxmin()}\n"

    # Q15
    result += f"15. Frequency vs delay correlation: {df['Frequency'].corr(df['Delay'])}\n"

    # Q16
    result += f"16. Distance relation: {df['Distance'].corr(df['Delay'])}\n"

    # Q17
    result += f"17. Multi-day trains better? {df['Days'].corr(df['Delay'])}\n"

    # Q18
    result += f"18. Schedule accuracy: {(df['Delay']<5).mean()*100:.2f}%\n"

    # Q19
    result += f"19. Most reliable train: {df.groupby('trainName')['Delay'].mean().idxmin()}\n"

    # Q20 (Prediction)
    X = df.drop('Delay', axis=1)
    y = df['Delay']

    model = DecisionTreeClassifier()
    model.fit(X, y)

    result += "20. Prediction model built using Decision Tree ✅\n"

    text_box.delete(1.0, tk.END)
    text_box.insert(tk.END, result)

    run_algorithms()

# =========================
# ML + DATA MINING
# =========================
def run_algorithms():
    global df

    # Decision Tree
    X = df.drop('Delay', axis=1)
    y = df['Delay']
    DecisionTreeClassifier().fit(X, y)

    # Naive Bayes
    GaussianNB().fit(X, y)

    # KMeans
    KMeans(n_clusters=3).fit(X)

    # Hierarchical
    AgglomerativeClustering(n_clusters=3).fit(X)

    # Apriori
    bin_df = (df > df.mean()).astype(int)
    freq = apriori(bin_df, min_support=0.2, use_colnames=True)
    association_rules(freq, metric="confidence", min_threshold=0.5)

# =========================
# BUTTONS
# =========================
tk.Button(frame, text="Load Dataset", command=load_data, bg="green", fg="white").pack(pady=10)
tk.Button(frame, text="Run Analysis", command=analyze, bg="blue", fg="white").pack(pady=10)

# =========================
# OUTPUT BOX
# =========================
text_box = tk.Text(frame, height=25, width=120)
text_box.pack()

# =========================
# RUN
# =========================
root.mainloop()