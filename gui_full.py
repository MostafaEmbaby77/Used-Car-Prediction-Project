import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("Agg")  # keep the plots inside the GUI, not in separate windows
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

BLACK, PANEL, BLUE, LIGHT, WHITE = "#0b0f19", "#131a2a", "#1d4ed8", "#60a5fa", "#e5e7eb"

# dark blue style for all plots (must be set before the project draws them)
plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": BLACK,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BLUE,
    "axes.titlecolor": LIGHT,
    "axes.prop_cycle": plt.cycler(color=[LIGHT, BLUE]),
})

# full_project.py calls plt.show() after each plot: save the figure instead
figures = []


def capture_figure():
    figures.append(plt.gcf())
    plt.figure()  # so the next plot starts on an empty figure


plt.show = capture_figure

import full_project as fp  # runs the whole project once


def apply_theme(root):
    root.configure(bg=BLACK)
    style = ttk.Style(root)
    style.theme_use("clam")  # this theme allows custom colors
    style.configure(".", background=BLACK, foreground=WHITE, fieldbackground=PANEL)
    style.configure("TNotebook.Tab", background=PANEL, foreground=WHITE, padding=(12, 6))
    style.map("TNotebook.Tab", background=[("selected", BLUE)])
    style.configure("TButton", background=BLUE, foreground="white", padding=6)
    style.map("TButton", background=[("active", LIGHT)])
    style.configure("Title.TLabel", foreground=LIGHT, font=("Arial", 13, "bold"))
    style.configure("Treeview", background=PANEL, foreground=WHITE,
                    fieldbackground=PANEL, rowheight=24)
    style.configure("Treeview.Heading", background=BLUE, foreground="white",
                    font=("Arial", 10, "bold"))
    style.map("Treeview", background=[("selected", BLUE)])
    style.map("Treeview.Heading", background=[("active", BLUE)])
    style.map("TCombobox", fieldbackground=[("readonly", PANEL)],
              foreground=[("readonly", WHITE)])


def add_page(tabs, title):
    frame = ttk.Frame(tabs, padding=8)
    tabs.add(frame, text=title)
    return frame


def add_table(parent, title, data):
    ttk.Label(parent, text=title, style="Title.TLabel").pack(anchor="w", pady=(6, 4))
    box = ttk.Frame(parent)
    box.pack(fill="both", expand=True)
    columns = [str(c) for c in data.columns]
    table = ttk.Treeview(box, columns=columns, show="headings",
                         height=min(len(data), 10))
    yscroll = ttk.Scrollbar(box, orient="vertical", command=table.yview)
    xscroll = ttk.Scrollbar(box, orient="horizontal", command=table.xview)
    table.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
    yscroll.pack(side="right", fill="y")
    xscroll.pack(side="bottom", fill="x")
    table.pack(fill="both", expand=True)
    for col in columns:
        table.heading(col, text=col)
        table.column(col, width=120, anchor="center")
    table.tag_configure("odd", background=BLACK)
    for i, row in enumerate(data.itertuples(index=False)):
        table.insert("", "end", values=list(row), tags=("odd",) if i % 2 else ())


def add_figure(tabs, title, fig):
    frame = ttk.Frame(tabs)
    tabs.add(frame, text=title)
    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)


def add_predict(tabs):
    frame = ttk.Frame(tabs)
    tabs.add(frame, text="Predict")
    inputs = {}
    for i, col in enumerate(fp.numeric + fp.categorical):
        ttk.Label(frame, text=col).grid(row=i, column=0, sticky="w", padx=10, pady=3)
        if col in fp.categorical:
            widget = ttk.Combobox(frame, values=sorted(fp.X[col].unique()), state="readonly")
            widget.set(fp.X[col].mode()[0])
        else:
            widget = ttk.Entry(frame)
            widget.insert(0, f"{fp.X[col].median():g}")
        widget.grid(row=i, column=1, pady=3)
        inputs[col] = widget

    output = ttk.Label(frame, font=("Arial", 14, "bold"))

    def predict():
        try:
            row = {c: float(inputs[c].get()) for c in fp.numeric}
        except ValueError:
            return messagebox.showerror("Error", "Numeric fields must contain numbers.")
        row.update({c: inputs[c].get() for c in fp.categorical})
        price = fp.pipes[fp.best].predict(pd.DataFrame([row]))[0]
        output.config(text=f"Estimated price: {price:,.0f}")

    end = len(inputs)
    ttk.Button(frame, text="Predict Price", command=predict).grid(row=end, column=1, pady=10)
    output.grid(row=end + 1, column=0, columnspan=2)


def main():
    root = tk.Tk()
    root.title("Car Price Prediction - Data Science Project")
    root.geometry("1100x700")
    apply_theme(root)
    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True)

    raw = add_page(tabs, "Raw Data")
    add_table(raw, f"First 10 rows (shape: {fp.data_unclean.shape})",
              fp.data_unclean.head(10))
    add_table(raw, f"Columns summary (duplicate rows: {fp.data_unclean.duplicated().sum()})",
              pd.DataFrame({
                  "Column": fp.data_unclean.columns,
                  "Type": fp.data_unclean.dtypes.astype(str).values,
                  "Missing": fp.data_unclean.isnull().sum().values,
              }))

    clean = add_page(tabs, "Cleaning")
    add_table(clean, "Before and after cleaning", pd.DataFrame({
        "Item": ["Rows", "Columns", "Duplicate rows", "Missing values"],
        "Before": [*fp.data_unclean.shape, fp.data_unclean.duplicated().sum(),
                   fp.data_unclean.isnull().sum().sum()],
        "After": [*fp.df.shape, fp.df.duplicated().sum(), fp.df.isnull().sum().sum()],
    }))
    add_table(clean, "First 20 clean rows", fp.df.head(20))

    for title, fig in zip(
        ["Before / After", "Year vs Price", "Correlation", "Actual vs Predicted"], figures
    ):
        add_figure(tabs, title, fig)
    evaluation = add_page(tabs, "Evaluation")
    scores = fp.results.copy()
    for col in ["CV R2", "Train R2", "Test R2"]:
        scores[col] = scores[col].map("{:.3f}".format)
    for col in ["MAE", "MSE", "RMSE"]:
        scores[col] = scores[col].map("{:,.0f}".format)
    add_table(evaluation, f"Model results (best: {fp.best})",
              scores.rename_axis("Model").reset_index())
    add_table(evaluation, "Actual vs. Predicted (first 10)",
              fp.comparison.head(10).map("{:,.0f}".format))
    ttk.Label(evaluation, text="Limitations: the price was capped, and capping "
              "was done before the split.").pack(anchor="w", pady=6)

    add_predict(tabs)
    root.mainloop()


if __name__ == "__main__":
    main()
